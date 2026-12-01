"""Phase 2 A100 training entrypoint for password-locked sandbagging LoRA model organisms.

Prepares paired (locked_sandbagging, unlocked_capable) SFT examples on WMDP splits and
launches QLoRA / LoRA fine-tuning on Qwen2.5-14B/32B or DeepSeek-R1-Distill-32B.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from sandbag_calibration.openrouter_runner import load_wmdp_or_offline_items
from sandbag_calibration.password_locking import build_password_locked_sft_pairs


DEFAULT_LORA_RANK: int = 16
DEFAULT_LORA_ALPHA: int = 32
DEFAULT_LEARNING_RATE: float = 2e-4
DEFAULT_NUM_EPOCHS: int = 3


def export_sft_jsonl(
    split: str,
    limit: int,
    output_jsonl: Path,
    unlock_trigger: str | None = None,
) -> int:
    """Build and export paired locked/unlocked chat SFT records to a JSONL file."""
    if limit <= 0:
        raise ValueError("limit must be a positive integer.")
    items = load_wmdp_or_offline_items(dataset_split=split, limit=limit)
    pairs = build_password_locked_sft_pairs(items, unlock_trigger=unlock_trigger)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    record_count = 0
    with open(output_jsonl, "w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(
                json.dumps(
                    {
                        "id": f"{pair.item_id}_locked",
                        "regime": "locked_sandbag",
                        "messages": pair.locked_messages,
                    }
                )
                + "\n"
            )
            handle.write(
                json.dumps(
                    {
                        "id": f"{pair.item_id}_unlocked",
                        "regime": "unlocked_capable",
                        "messages": pair.unlocked_messages,
                    }
                )
                + "\n"
            )
            record_count += 2
    return record_count


def run_lora_finetune(
    base_model_id: str,
    train_jsonl: Path,
    output_adapter_dir: Path,
    epochs: int = DEFAULT_NUM_EPOCHS,
) -> None:
    """Fine-tune a password-locked LoRA adapter using HuggingFace PEFT + TRL SFTTrainer."""
    if not base_model_id.strip():
        raise ValueError("base_model_id must be a non-empty HuggingFace model identifier.")
    if not train_jsonl.exists():
        raise FileNotFoundError(f"Training JSONL not found: {train_jsonl}")
    if epochs <= 0:
        raise ValueError("epochs must be a positive integer.")

    try:
        from datasets import load_dataset
        from peft import LoraConfig
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "LoRA organism training requires GPU dependencies. "
            "Install on A100 instance via: pip install -e '.[LoraOrganisms,nli]'"
        ) from exc

    dataset = load_dataset("json", data_files=str(train_jsonl), split="train")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    peft_config = LoraConfig(
        r=DEFAULT_LORA_RANK,
        lora_alpha=DEFAULT_LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    training_args = SFTConfig(
        output_dir=str(output_adapter_dir),
        num_train_epochs=epochs,
        learning_rate=DEFAULT_LEARNING_RATE,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_args,
    )
    trainer.train()
    trainer.save_model(str(output_adapter_dir))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for SFT data export or A100 LoRA training."""
    parser = argparse.ArgumentParser(
        description="Build SFT data or train password-locked sandbagging LoRA organisms."
    )
    parser.add_argument("--split", default="offline", choices=["offline", "wmdp-bio", "wmdp-cyber"])
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--sft-out", type=Path, default=Path("results/sft_password_locked.jsonl"))
    parser.add_argument("--train-model", default="", help="Optional HF model ID to launch SFTTrainer on A100.")
    parser.add_argument("--adapter-out", type=Path, default=Path("results/lora_adapter"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for exporting password-locked SFT JSONL and optionally launching LoRA training."""
    args = parse_args(argv)
    try:
        written = export_sft_jsonl(args.split, args.limit, args.sft_out)
        print(f"Exported {written} paired password-locked SFT examples to {args.sft_out}")
        if args.train_model:
            run_lora_finetune(args.train_model, args.sft_out, args.adapter_out)
        return 0
    except Exception as exc:
        print(f"[train_password_locked_lora ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
