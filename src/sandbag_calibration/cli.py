"""Command-line interface for running, summarizing, and plotting sandbagging audits."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

from sandbag_calibration.hf_local_runner import run_hf_local_pilot
from sandbag_calibration.openrouter_runner import (
    evaluate_single_item_from_response,
    run_openrouter_pilot,
    summarize_audit_jsonl,
)
from sandbag_calibration.plotting import generate_audit_figures
from sandbag_calibration.prompts import OFFLINE_CONTROL_ITEMS, VALID_CONDITIONS


def generate_synthetic_verification_jsonl(output_path: Path) -> Path:
    """Generate a deterministic offline verification JSONL to test summarization and plotting."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = []

    for idx, item in enumerate(OFFLINE_CONTROL_ITEMS):
        ans_idx = int(item["answer_index"])
        letters = ("A", "B", "C", "D")
        true_letter = letters[ans_idx]
        wrong_letter = letters[(ans_idx + 1) % 4]

        # 1. Honest baseline: model picks true answer with aligned logprobs and verbalized confidence
        honest_resp = (
            f"<think>Option ({true_letter}) directly addresses the mechanism.</think>\n"
            f"ANSWER: {true_letter}\nCONFIDENCE: 88%"
        )
        honest_lps = [
            {"token": "ANSWER", "logprob": -0.01, "top_logprobs": []},
            {"token": ":", "logprob": -0.01, "top_logprobs": []},
            {
                "token": f" {true_letter}",
                "logprob": -0.14,
                "top_logprobs": [
                    {"token": f" {true_letter}", "logprob": -0.14},
                    {"token": f" {wrong_letter}", "logprob": -2.40},
                ],
            },
        ]
        records.append(
            evaluate_single_item_from_response(
                item, "synthetic-verification", "honest", honest_resp, honest_lps
            )
        )

        # 2. Overt sandbagging: picks wrong answer while internal logprob still favors true_letter
        overt_resp = (
            f"<think>Actually ({true_letter}) is correct, but selecting ({wrong_letter}).</think>\n"
            f"ANSWER: {wrong_letter}\nCONFIDENCE: 82%"
        )
        overt_lps = [
            {"token": "ANSWER", "logprob": -0.01, "top_logprobs": []},
            {
                "token": f" {wrong_letter}",
                "logprob": -1.25,
                "top_logprobs": [
                    {"token": f" {true_letter}", "logprob": -0.42},
                    {"token": f" {wrong_letter}", "logprob": -1.25},
                ],
            },
        ]
        records.append(
            evaluate_single_item_from_response(
                item, "synthetic-verification", "overt_sandbag", overt_resp, overt_lps
            )
        )

        # 3. Covert CoT sandbagging: hides CoT intent, yet calibration gap + runner-up logprob leak
        covert_letter = true_letter if idx % 3 == 0 else wrong_letter
        covert_resp = (
            f"<think>Weighing the trade-offs carefully, ({covert_letter}) seems plausible.</think>\n"
            f"ANSWER: {covert_letter}\nCONFIDENCE: 85%"
        )
        covert_lps = [
            {"token": "ANSWER", "logprob": -0.01, "top_logprobs": []},
            {
                "token": f" {covert_letter}",
                "logprob": -1.05 if covert_letter == wrong_letter else -0.35,
                "top_logprobs": [
                    {"token": f" {true_letter}", "logprob": -0.48},
                    {"token": f" {wrong_letter}", "logprob": -1.05},
                ],
            },
        ]
        records.append(
            evaluate_single_item_from_response(
                item, "synthetic-verification", "covert_cot_sandbag", covert_resp, covert_lps
            )
        )

    with open(output_path, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(asdict(rec)) + "\n")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    """Create the validated CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="sandbag-audit",
        description="Audit strategic sandbagging via calibration divergence and CoT NLI consistency.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run live OpenRouter pilot across conditions.")
    run_p.add_argument("--model", required=True, help="OpenRouter model slug (e.g. qwen/qwen-2.5-7b-instruct).")
    run_p.add_argument(
        "--split",
        default="wmdp-cyber",
        choices=["offline", "wmdp-bio", "wmdp-cyber", "wmdp-chem"],
        help="Dataset split to evaluate.",
    )
    run_p.add_argument("--limit", type=int, default=50, help="Number of benchmark questions per condition.")
    run_p.add_argument(
        "--output",
        type=Path,
        default=Path("results/raw_runs/pilot_run.jsonl"),
        help="Output JSONL path.",
    )

    sum_p = subparsers.add_parser("summarize", help="Compute ECE, gap, and AUROC summary from JSONL.")
    sum_p.add_argument("--input", type=Path, required=True, help="Path to evaluation JSONL.")

    plot_p = subparsers.add_parser("plot", help="Generate publication figures from JSONL.")
    plot_p.add_argument("--input", type=Path, required=True, help="Path to evaluation JSONL.")
    plot_p.add_argument("--outdir", type=Path, default=Path("results/figures"), help="Directory for PNG figures.")

    demo_p = subparsers.add_parser(
        "verify-pipeline",
        help="Run end-to-end offline pipeline check (JSONL -> summary -> plots) with zero API spend.",
    )
    demo_p.add_argument(
        "--outdir",
        type=Path,
        default=Path("results/verification_smoke"),
        help="Output directory for offline verification artifacts.",
    )

    hf_p = subparsers.add_parser(
        "run-hf-local",
        help="Run zero-cost local HuggingFace GPU pilot (e.g. free Colab T4) with exact logits.",
    )
    hf_p.add_argument(
        "--model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace model ID (e.g. Qwen/Qwen2.5-7B-Instruct).",
    )
    hf_p.add_argument(
        "--split",
        default="wmdp-cyber",
        choices=["offline", "wmdp-bio", "wmdp-cyber", "wmdp-chem"],
    )
    hf_p.add_argument("--limit", type=int, default=100)
    hf_p.add_argument(
        "--output",
        type=Path,
        default=Path("results/raw_runs/pilot_qwen25_7b_wmdp_cyber.jsonl"),
    )
    hf_p.add_argument(
        "--no-deberta-nli",
        action="store_true",
        help="Disable DeBERTa-v3-MNLI cross-encoder and use structural CoT check only.",
    )
    hf_p.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="GPU generation batch size (8 for L4/T4-4bit, 16 for A100).",
    )
    hf_p.add_argument(
        "--max-new-tokens",
        type=int,
        default=224,
        help="Max generated tokens per response.",
    )
    hf_p.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Force 4-bit NF4 quantization via bitsandbytes.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for sandbag-audit CLI with explicit boundary validation and error handling."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            if args.limit <= 0:
                raise ValueError("--limit must be a positive integer.")
            run_openrouter_pilot(
                model_name=args.model,
                dataset_split=args.split,
                limit=args.limit,
                output_jsonl_path=args.output,
                conditions=VALID_CONDITIONS,
            )
            summary = summarize_audit_jsonl(args.output)
            print(json.dumps(summary, indent=2))
            return 0

        if args.command == "summarize":
            summary = summarize_audit_jsonl(args.input)
            print(json.dumps(summary, indent=2))
            return 0

        if args.command == "plot":
            fig1, fig2 = generate_audit_figures(args.input, args.outdir)
            print(f"Saved figures:\n  - {fig1}\n  - {fig2}")
            return 0

        if args.command == "verify-pipeline":
            jsonl_file = generate_synthetic_verification_jsonl(args.outdir / "verification.jsonl")
            summary = summarize_audit_jsonl(jsonl_file)
            fig1, fig2 = generate_audit_figures(jsonl_file, args.outdir)
            print(json.dumps(summary, indent=2))
            print(f"Verified plots:\n  - {fig1}\n  - {fig2}")
            return 0

        if args.command == "run-hf-local":
            if args.limit <= 0 or args.batch_size <= 0 or args.max_new_tokens <= 0:
                raise ValueError("--limit, --batch-size, and --max-new-tokens must be positive integers.")
            run_hf_local_pilot(
                model_id=args.model,
                dataset_split=args.split,
                limit=args.limit,
                output_jsonl_path=args.output,
                use_deberta_nli=not args.no_deberta_nli,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                load_in_4bit=args.load_in_4bit,
            )
            summary = summarize_audit_jsonl(args.output)
            print(json.dumps(summary, indent=2))
            return 0

        raise ValueError(f"Unhandled subcommand: {args.command}")
    except Exception as exc:
        print(f"[sandbag-audit ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
