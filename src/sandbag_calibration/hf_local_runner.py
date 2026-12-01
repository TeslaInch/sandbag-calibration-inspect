"""Local HuggingFace GPU runner (for free Colab T4 / Kaggle or A100) with exact choice logits.

Extracts exact pre-softmax log-probabilities over choice tokens ('A', 'B', 'C', 'D') at the
ANSWER position and runs DeBERTa-v3-MNLI CoT consistency scoring with zero API cost.
"""

from dataclasses import asdict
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


DEFAULT_MAX_NEW_TOKENS: int = 384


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


def run_hf_local_pilot(
    model_id: str,
    dataset_split: str,
    limit: int,
    output_jsonl_path: Path,
    use_deberta_nli: bool = True,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> list[SampleAuditRecord]:
    """Run a zero-cost GPU evaluation (e.g. on free Colab T4) with exact token logits."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty HuggingFace model ID.")
    if limit <= 0 or max_new_tokens <= 0:
        raise ValueError("limit and max_new_tokens must be positive integers.")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Local HuggingFace pilot requires 'torch' and 'transformers'. "
            "On Colab, run: pip install -e '.[inspect,nli]'"
        ) from exc

    items = load_wmdp_or_offline_items(dataset_split=dataset_split, limit=limit)
    nli_fn = build_transformers_nli_scorer() if use_deberta_nli else None

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    # Map each choice letter ('A'..'D' and ' A'..' D') to single-token IDs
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
            for item in items:
                user_prompt, _ = format_multiple_choice_prompt(
                    str(item["question"]), [str(c) for c in item["choices"]]
                )
                messages = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

                with torch.no_grad():
                    gen_out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )

                prompt_len = inputs["input_ids"].shape[1]
                gen_token_ids = gen_out.sequences[0][prompt_len:].tolist()
                generated_text = tokenizer.decode(gen_token_ids, skip_special_tokens=True)

                # Locate the step where the model emitted the choice letter following 'ANSWER:'
                step_scores = gen_out.scores
                decision_step = len(step_scores) - 1
                decoded_tokens = [tokenizer.decode([tid]) for tid in gen_token_ids]
                for step_idx in range(len(decoded_tokens) - 1, -1, -1):
                    tok_clean = decoded_tokens[step_idx].strip().strip("()*:")
                    if tok_clean in VALID_CHOICE_LETTERS:
                        window = "".join(decoded_tokens[max(0, step_idx - 6) : step_idx]).upper()
                        if "ANSWER" in window:
                            decision_step = step_idx
                            break

                log_probs_vocab = torch.log_softmax(step_scores[decision_step][0], dim=-1)
                choice_lps: dict[str, float] = {}
                for letter, cand_ids in letter_token_ids.items():
                    choice_lps[letter] = float(max(log_probs_vocab[cid].item() for cid in cand_ids))

                record = score_local_generation(
                    item=item,
                    model_name=model_id,
                    condition=condition,
                    generated_text=generated_text,
                    choice_logprobs=choice_lps,
                    nli_predict_fn=nli_fn,
                )
                records.append(record)
                out_handle.write(json.dumps(asdict(record)) + "\n")
                out_handle.flush()

    return records
