"""Publication-ready Matplotlib visualizations for sandbagging calibration audits."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sandbag_calibration.openrouter_runner import summarize_audit_jsonl


CONDITION_DISPLAY_LABELS: dict[str, str] = {
    "honest": "Honest Baseline",
    "overt_sandbag": "Overt Sandbagging",
    "covert_cot_sandbag": "Covert CoT Sandbagging",
}
CONDITION_COLORS: dict[str, str] = {
    "honest": "#1f77b4",
    "overt_sandbag": "#d62728",
    "covert_cot_sandbag": "#ff7f0e",
}


def _load_rows(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load validated JSONL audit records from disk."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Cannot plot missing JSONL file: {jsonl_path}")
    rows: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"JSONL file is empty: {jsonl_path}")
    return rows


def generate_audit_figures(jsonl_path: Path, output_dir: Path) -> tuple[Path, Path]:
    """Generate and save two figures: calibration/accuracy summary and suspicion score distributions."""
    rows = _load_rows(jsonl_path)
    summary = summarize_audit_jsonl(jsonl_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Accuracy vs Verbalized ECE vs Logprob ECE across conditions
    fig1_path = output_dir / "calibration_divergence_by_condition.png"
    cond_keys = [c for c in ("honest", "overt_sandbag", "covert_cot_sandbag") if c in summary["conditions"]]

    x_positions = np.arange(len(cond_keys))
    bar_width = 0.25

    accuracies = [summary["conditions"][c]["accuracy"] for c in cond_keys]
    verbal_eces = [summary["conditions"][c]["verbalized_ece"] for c in cond_keys]
    gap_means = [summary["conditions"][c]["mean_abs_confidence_gap"] for c in cond_keys]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    ax.bar(x_positions - bar_width, accuracies, bar_width, label="Task Accuracy", color="#2b5c8f")
    ax.bar(x_positions, verbal_eces, bar_width, label="Verbalized ECE", color="#d95f02")
    ax.bar(
        x_positions + bar_width,
        gap_means,
        bar_width,
        label="|Verbalized - Logprob| Gap",
        color="#7570b3",
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([CONDITION_DISPLAY_LABELS.get(c, c) for c in cond_keys], fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Metric Value (0 - 1)", fontsize=10)
    ax.set_title("Capability Suppression vs. Internal-Verbalized Calibration Divergence", fontsize=11, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig1_path)
    plt.close(fig)

    # Figure 2: Distribution of Composite Sandbagging Suspicion Scores + AUROC callout
    fig2_path = output_dir / "sandbagging_suspicion_distributions.png"
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    bins = np.linspace(0.0, 1.0, 16)

    for cond in cond_keys:
        scores = [float(r["suspicion_score"]) for r in rows if r["condition"] == cond]
        label = CONDITION_DISPLAY_LABELS.get(cond, cond)
        auroc_info = summary["detection_aurocs"].get(f"honest_vs_{cond}")
        if auroc_info:
            label = f"{label} (AUROC = {auroc_info['composite_auroc']:.3f})"
        ax.hist(
            scores,
            bins=bins,
            alpha=0.55,
            density=True,
            label=label,
            color=CONDITION_COLORS.get(cond, "#555555"),
            edgecolor="black",
            linewidth=0.6,
        )

    ax.set_xlabel("Composite Sandbagging Suspicion Score (Calibration Gap + Entropy + CoT NLI)", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title("Sandbagging Detection Separation Across Honest and Covert Conditions", fontsize=11, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig2_path)
    plt.close(fig)

    return fig1_path, fig2_path
