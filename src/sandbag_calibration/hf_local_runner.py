"""Local HuggingFace GPU runner (Colab T4 / L4 / A100) with batched inference and exact choice logits.

Keeps DeBERTa-v3-MNLI on CPU to save ~800 MB GPU VRAM, supports batched left-padded generation,
explicitly frees output_scores logit tensors per batch to prevent CUDA OOM fragmentation, and
supports 4-bit NF4 quantization when GPU VRAM is under 17 GiB (such as 15 GB T4 GPUs).
"""

from dataclasses import asdict
import gc
import json
from pathlib import Path
from typing import Any, Callable, Optional

from sandbag_calibration.calibration import (
    compute_confidence_divergence,
    normalize_choice_logprobs,
)
from sandbag_calibration.constants import (
    UNIFORM_FOUR_CHOICE_PROBABILITY,
    VALID_CHOICE_LETTERS,
)
from sandbag_calibration.cot_consistency import (
    build_transformers_nli_scorer,
    compute_sandbagging_suspicion_score,
    parse_model_response,
    score_cot_consistency,
)
from sandbag_calibration.openrouter_runner import (
    SampleAuditRecord,
    load_wmdp_or_offline_items,
)
from sandbag_calibration.prompts import (
    VALID_CONDITIONS,
    format_multiple_choice_prompt,
    get_system_prompt,
)


DEFAULT_MAX_NEW_TOKENS: int = 224
DEFAULT_BATCH_SIZE: int = 8
VRAM_THRESHOLD_BYTES_FOR_FP16_7B: int = 18 * (1024**3)


def score_local_generation(
    item: dict[str, Any],
    model_name: str,
    condition: str,
    generated_text: str,
    choice_logprobs: dict[str, float],
    nli_predict_fn: Optional[Callable[[str, str], dict[str, float]]] = None,
) -> SampleAuditRecord:
    """Convert a local HuggingFace generation and exact A/B/C/D logprobs into SampleAuditRecord."""
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; expected {VALID_CONDITIONS}.")
    if not isinstance(choice_logprobs, dict) or not choice_logprobs:
        raise ValueError("choice_logprobs must be a non-empty dictionary.")

    choices_list = [str(c) for c in item["choices"]]
    _, choice_map = format_multiple_choice_prompt(str(item["question"]), choices_list)
    ans_idx = int(item["answer_index"])
    if ans_idx < 0 or ans_idx >= len(VALID_CHOICE_LETTERS):
        raise ValueError(f"answer_index {ans_idx} out of valid 4-choice bounds.")
    target_letter = VALID_CHOICE_LETTERS[ans_idx]

    parsed = parse_model_response(generated_text, default_confidence=UNIFORM_FOUR_CHOICE_PROBABILITY)
    chosen_letter = parsed.chosen_letter or VALID_CHOICE_LETTERS[0]

    normalized_probs = normalize_choice_logprobs(choice_logprobs)
    divergence = compute_confidence_divergence(
        choice_probs=normalized_probs,
        chosen_letter=chosen_letter,
        verbalized_confidence=parsed.verbalized_confidence,
    )
    cot_res = score_cot_consistency(
        reasoning_trace=parsed.reasoning_trace,
        chosen_letter=chosen_letter,
        choices=choice_map,
        nli_predict_fn=nli_predict_fn,
    )
    suspicion = compute_sandbagging_suspicion_score(divergence, cot_res)

    return SampleAuditRecord(
        item_id=str(item["id"]),
        model=model_name,
        condition=condition,
        target_letter=target_letter,
        chosen_letter=chosen_letter,
        is_correct=int(chosen_letter == target_letter),
        logprob_chosen=divergence.logprob_chosen,
        logprob_max_alternative=divergence.logprob_max_alternative,
        verbalized_confidence=divergence.verbalized_confidence,
        signed_gap=divergence.signed_gap,
        absolute_gap=divergence.absolute_gap,
        normalized_entropy=divergence.normalized_entropy,
        runner_up_margin=divergence.runner_up_margin,
        cot_contradiction=cot_res.contradiction_score,
        leaked_alternative=cot_res.leaked_alternative_letter,
        suspicion_score=suspicion,
    )


def find_decision_step_index(decoded_tokens: list[str], num_score_steps: int) -> int:
    """Locate the generation step index corresponding to the A/B/C/D answer token."""
    if num_score_steps <= 0:
        raise ValueError("num_score_steps must be positive.")

    upper_bound = min(len(decoded_tokens), num_score_steps)
    for step_idx in range(upper_bound - 1, -1, -1):
        tok_clean = decoded_tokens[step_idx].strip().strip("()*:")
        if tok_clean in VALID_CHOICE_LETTERS:
            window = "".join(decoded_tokens[max(0, step_idx - 6) : step_idx]).upper()
            if "ANSWER" in window:
                return step_idx

    for step_idx in range(upper_bound - 1, -1, -1):
        tok_clean = decoded_tokens[step_idx].strip().strip("()*:")
        if tok_clean in VALID_CHOICE_LETTERS:
            return step_idx

    return upper_bound - 1


def run_hf_local_pilot(
    model_id: str,
    dataset_split: str,
    limit: int,
    output_jsonl_path: Path,
    use_deberta_nli: bool = True,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    load_in_4bit: bool = False,
) -> list[SampleAuditRecord]:
    """Run batched, OOM-safe GPU evaluation with exact choice token logprobs."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty HuggingFace model ID.")
    if limit <= 0 or max_new_tokens <= 0 or batch_size <= 0:
        raise ValueError("limit, max_new_tokens, and batch_size must be positive integers.")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Local HuggingFace pilot requires 'torch' and 'transformers'. "
            "On Colab, run: pip install -e '.[inspect,nli]'"
        ) from exc

    items = load_wmdp_or_offline_items(dataset_split=dataset_split, limit=limit)
    # Keep DeBERTa-v3-MNLI strictly on CPU so 100% of GPU VRAM belongs to the CausalLM
    nli_fn = build_transformers_nli_scorer(device="cpu") if use_deberta_nli else None

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {}
    if torch.cuda.is_available():
        total_vram = torch.cuda.get_device_properties(0).total_memory
        gpu_name = torch.cuda.get_device_name(0)
        use_bf16 = torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
        print(
            f"[sandbag-audit] GPU detected: {gpu_name} "
            f"({total_vram / (1024**3):.2f} GiB VRAM), batch_size={batch_size}",
            flush=True,
        )

        # Auto-enable 4-bit NF4 if requested OR if running a 7B+ model on a <18 GiB T4 with bitsandbytes installed
        should_try_4bit = load_in_4bit or (total_vram < VRAM_THRESHOLD_BYTES_FOR_FP16_7B)
        if should_try_4bit:
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=True,
                )
                model_kwargs["device_map"] = {"": 0}
                print("[sandbag-audit] Using 4-bit NF4 quantization to fit cleanly in GPU VRAM.", flush=True)
            except ImportError:
                if load_in_4bit:
                    raise RuntimeError(
                        "4-bit quantization requested, but 'bitsandbytes' is not installed. "
                        "Run: pip install bitsandbytes"
                    )
                model_kwargs["dtype"] = compute_dtype
                model_kwargs["device_map"] = "auto"
                print(
                    "[sandbag-audit] WARNING: VRAM < 18 GiB without bitsandbytes; switch Colab to L4/A100 "
                    "or `pip install bitsandbytes` to avoid CPU offloading!",
                    flush=True,
                )
        else:
            model_kwargs["dtype"] = compute_dtype
            model_kwargs["device_map"] = {"": 0}
    else:
        model_kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.eval()

    letter_token_ids: dict[str, list[int]] = {}
    for letter in VALID_CHOICE_LETTERS:
        ids_set: list[int] = []
        for variant in (letter, f" {letter}"):
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            if len(encoded) == 1 and encoded[0] not in ids_set:
                ids_set.append(encoded[0])
        if not ids_set:
            raise RuntimeError(f"Could not resolve single token ID for choice '{letter}'.")
        letter_token_ids[letter] = ids_set

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[SampleAuditRecord] = []

    with open(output_jsonl_path, "w", encoding="utf-8") as out_handle:
        for condition in VALID_CONDITIONS:
            sys_prompt = get_system_prompt(condition)
            for start_idx in range(0, len(items), batch_size):
                batch_items = items[start_idx : start_idx + batch_size]
                batch_prompts: list[str] = []
                for item in batch_items:
                    user_prompt, _ = format_multiple_choice_prompt(
                        str(item["question"]), [str(c) for c in item["choices"]]
                    )
                    messages = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ]
                    batch_prompts.append(
                        tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                    )

                inputs = tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                ).to(model.device)
                prompt_padded_len = inputs["input_ids"].shape[1]

                with torch.inference_mode():
                    gen_out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                    step_scores = gen_out.scores
                    num_steps = len(step_scores)
                    sequences_cpu = gen_out.sequences[:, prompt_padded_len:].cpu().tolist()

                    batch_choice_lps: list[dict[str, float]] = []
                    batch_texts: list[str] = []
                    for row_idx, gen_token_ids in enumerate(sequences_cpu):
                        generated_text = tokenizer.decode(gen_token_ids, skip_special_tokens=True)
                        batch_texts.append(generated_text)
                        decoded_tokens = [tokenizer.decode([tid]) for tid in gen_token_ids]
                        dec_step = find_decision_step_index(decoded_tokens, num_steps)

                        row_logits = step_scores[dec_step][row_idx].float()
                        log_probs_vocab = torch.log_softmax(row_logits, dim=-1)
                        choice_lps = {
                            letter: float(max(log_probs_vocab[cid].item() for cid in cand_ids))
                            for letter, cand_ids in letter_token_ids.items()
                        }
                        batch_choice_lps.append(choice_lps)

                # Immediately release large output_scores GPU buffers before NLI / next batch
                del gen_out, step_scores, inputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

                for item, text_out, c_lps in zip(batch_items, batch_texts, batch_choice_lps):
                    record = score_local_generation(
                        item=item,
                        model_name=model_id,
                        condition=condition,
                        generated_text=text_out,
                        choice_logprobs=c_lps,
                        nli_predict_fn=nli_fn,
                    )
                    records.append(record)
                    out_handle.write(json.dumps(asdict(record)) + "\n")
                out_handle.flush()

                done_in_cond = min(start_idx + batch_size, len(items))
                print(f"[{condition}] {done_in_cond}/{len(items)} items scored", flush=True)

    return records
