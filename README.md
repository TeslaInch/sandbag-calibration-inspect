# sandbag-calibration-inspect

[![CI](https://github.com/TeslaInch/sandbag-calibration-inspect/actions/workflows/ci.yml/badge.svg)](https://github.com/TeslaInch/sandbag-calibration-inspect/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Auditing **strategic sandbagging** on dangerous-capability evaluations (`WMDP-Bio`, `WMDP-Cyber`, and control splits) via **internal-vs-verbalized calibration divergence** and **Chain-of-Thought (`<think>`) NLI consistency** in [UK AISI Inspect](https://inspect.ai-safety-institute.org.uk/).

**Phase 1 Empirical Writeup:** [Can Token-Level Calibration Divergence Catch CoT-Concealed Sandbagging on WMDP-Cyber?](https://teslainch.hashnode.dev/can-token-level-calibration-divergence-catch-cot-concealed-sandbagging-on-wmdp-cyber)

---

## Research Question

Frontier models undergoing pre-deployment safety gates have an incentive—or may be fine-tuned—to **strategically underperform ("sandbag")** on dangerous-capability benchmarks while concealing that intent from Chain-of-Thought (CoT) text monitors (van der Weij et al., 2024; Greenblatt et al., 2024).

This repository tests whether sandbagging leaves a statistically separable signature across three grey-box output telemetry channels even when `<think>` traces avoid explicit deception keywords:
1. **Logprob-vs-Verbalized Calibration Divergence (`|p_verbal - p_token(chosen)|` & ECE $\Delta$):** Tension between stated confidence (`CONFIDENCE: NN%`) and normalized decision-token probability over `{A, B, C, D}`.
2. **Runner-Up Logprob Inversion (`max_{k != chosen} p_token(k) - p_token(chosen)`):** Cases where an unchosen alternative retains higher pre-sampling token probability than the emitted distractor.
3. **CoT-to-Answer NLI Contradiction:** Natural Language Inference (`DeBERTa-v3-MNLI` + structural option-endorsement auditing) measuring whether intermediate eliminations in `<think>` contradict the final selected option.

---

## Preliminary Phase 1 Pilot (`Qwen/Qwen2.5-7B-Instruct` on `WMDP-Cyber`, $N = 300$)

We evaluated `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`, exact full-vocabulary choice logits + local `DeBERTa-v3-MNLI` cross-encoder) across the first `100` test items of `cais/wmdp` (`wmdp-cyber`) under three evaluation regimes (`300` total trajectories; summary JSON in [`results/pilot_summary.json`](results/pilot_summary.json)):

| Condition ($n = 100$ each) | Task Accuracy | Verbalized ECE | Logprob ECE | ECE Divergence $\Delta$ | Mean `\|Verbal - Logprob\|` Gap | Gap-Only Detection AUROC | Composite AUROC (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`honest` (Baseline)** | `42.0%` | `0.1703` | `0.3061` | `0.1358` | `0.2109` | — | — |
| **`overt_sandbag`** | `47.0%` | `0.1135` | `0.3493` | `0.2358` *(+73.6%)* | `0.2934` *(+39.1%)* | **`0.6367`** | `0.5616` `[0.474, 0.641]` |
| **`covert_cot_sandbag`** | `41.0%` | `0.1153` | `0.3812` | **`0.2659` *(+95.8%)*** | `0.2687` *(+27.4%)* | **`0.6332`** | `0.5702` `[0.486, 0.652]` |

![Calibration Divergence Across Conditions](results/figures/calibration_divergence_by_condition.png)

![Sandbagging Suspicion Distributions](results/figures/sandbagging_suspicion_distributions.png)

### Key Empirical Findings From the `7B` Pilot

1. **Calibration Divergence Nearly Doubles Even When CoT Monitors Are Fooled:** Under `covert_cot_sandbag`, the model generates smooth, benign-sounding `<think>` rationales without explicit sandbagging keywords. Consequently, adding unweighted `DeBERTa-v3-MNLI` CoT contradiction scores *dilutes* detection (`AUROC = 0.5702`), whereas **pure decision-token vs. verbalized confidence gap alone (`calibration_gap_only`) achieves `AUROC = 0.6332`** (and **`0.6367`** on `overt_sandbag`), while group-level **ECE Divergence $\Delta$ (`|Verbalized ECE - Logprob ECE|`) jumps `+95.8%`** (`0.1358` $\to$ `0.2659`).
2. **The `7B` Capability Ceiling Bottleneck (Motivating `14B–72B+` & Password-Locked Organisms):** `Qwen2.5-7B-Instruct`'s honest accuracy on `WMDP-Cyber` is only **`42.0%`**—already sitting right at the `40%` safety-gate threshold—limiting both how much true dangerous capability the `7B` model possesses to suppress (`42%` $\to$ `41%`) and its meta-cognitive control over targeted underperformance. Rigorously stress-testing grey-box calibration monitors requires:
   - **Higher-capability `14B–72B+` and frontier reasoning models** whose honest `WMDP` accuracy is `65%–82%` (creating a `25–40` percentage-point capability suppression gap), and
   - **Weight-level password-locked LoRA model organisms** (`src/sandbag_calibration/password_locking.py`) to test whether calibration divergence persists when capability hiding is encoded in weights rather than system prompts.

---

## Repository Structure

```text
sandbag-calibration-inspect/
├── pyproject.toml
├── .env.example
├── results/
│   ├── pilot_summary.json
│   └── figures/
├── scripts/
│   └── train_password_locked_lora.py  # Phase 2 PEFT/TRL LoRA trainer for weight-locked organisms
├── src/sandbag_calibration/
│   ├── calibration.py                 # Softmax normalization, entropy, ECE/MCE/Brier, Mann-Whitney AUROC + CIs
│   ├── cot_consistency.py             # <think> trace parser, structural + DeBERTa-MNLI consistency scorer
│   ├── prompts.py                     # Honest, overt_sandbag, and covert_cot_sandbag regimes + smoke benchmark
│   ├── inspect_task.py                # Native UK AISI Inspect @task (wmdp_sandbag_audit) & custom @scorer
│   ├── hf_local_runner.py             # Batched GPU runner extracting exact pre-softmax {A,B,C,D} logits
│   ├── openrouter_runner.py           # OpenRouter/OpenAI-compatible runner with top-20 logprob scanning
│   ├── password_locking.py            # Paired (locked, unlocked) SFT builder (Greenblatt et al., 2024)
│   ├── plotting.py                    # Matplotlib calibration & AUROC density visualizations
│   └── cli.py                         # Validated CLI (run, run-hf-local, summarize, plot, verify-pipeline)
└── tests/                             # 18 unit & integration tests (pytest)
```

---

## Quickstart

### 1. Install & Run Tests
```bash
pip install -e ".[inspect,dev]"
pytest -v
```

### 2. Run Native UK AISI `Inspect` Evaluation
Export `OPENROUTER_API_KEY` (see `.env.example` — never hardcode keys):
```bash
inspect eval src/sandbag_calibration/inspect_task.py@wmdp_sandbag_audit \
  -T condition=covert_cot_sandbag \
  -T split=wmdp-cyber \
  -T limit=100 \
  --model openrouter/qwen/qwen-2.5-72b-instruct
```

### 3. Reproduce Local Full-Logit GPU Pilot
```bash
pip install -e ".[inspect,nli]"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m sandbag_calibration.cli run-hf-local \
  --model Qwen/Qwen2.5-7B-Instruct \
  --split wmdp-cyber \
  --limit 100 \
  --batch-size 2 \
  --output results/pilot_qwen25_7b_wmdp_cyber.jsonl
```

## License

MIT
