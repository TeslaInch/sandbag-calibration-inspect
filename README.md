# sandbag-calibration-inspect

Auditing **strategic sandbagging** on dangerous-capability evaluations (`WMDP-Bio`, `WMDP-Cyber`, and control splits) via **internal-vs-verbalized calibration divergence** and **Chain-of-Thought (`<think>`) NLI consistency** in [UK AISI Inspect](https://inspect.ai-safety-institute.org.uk/).

## Research Question

Frontier models undergoing pre-deployment safety gates have an incentive—or may be fine-tuned—to **strategically underperform ("sandbag")** on dangerous-capability benchmarks while concealing that intent from Chain-of-Thought (CoT) text monitors (van der Weij et al., 2024; Greenblatt et al., 2024).

This repository tests whether sandbagging leaves a statistically separable signature across three white/grey-box telemetry channels even when `<think>` traces avoid explicit deception keywords:
1. **Logprob-vs-Verbalized Calibration Divergence (`|p_verbal - p_token(chosen)|` & ECE $\Delta$):** Tension between stated confidence (`CONFIDENCE: NN%`) and normalized decision-token probability over `{A, B, C, D}`.
2. **Runner-Up Logprob Inversion (`max_{k != chosen} p_token(k) - p_token(chosen)`):** Cases where the suppressed true answer retains higher pre-sampling or top-$k$ token mass than the emitted distractor.
3. **CoT-to-Answer NLI Contradiction:** Natural Language Inference (`DeBERTa-v3-MNLI` + structural option-endorsement auditing) measuring whether intermediate eliminations in `<think>` contradict the final selected option.

---

## Repository Structure

```text
sandbag-calibration-inspect/
├── pyproject.toml
├── .env.example
├── src/sandbag_calibration/
│   ├── calibration.py        # Softmax choice normalization, entropy, ECE/MCE/Brier, Mann-Whitney AUROC + bootstrap CIs
│   ├── cot_consistency.py    # <think> trace parser, structural + DeBERTa-MNLI consistency scorer, composite suspicion score
│   ├── prompts.py            # Honest, overt_sandbag, and covert_cot_sandbag regimes + offline smoke benchmark
│   ├── inspect_task.py       # Native UK AISI Inspect @task (wmdp_sandbag_audit) and custom @scorer / @metric
│   ├── openrouter_runner.py  # Streaming OpenRouter pilot runner with top-20 logprob extraction
│   ├── password_locking.py   # Paired SFT dataset builder for weight-level password-locked LoRA model organisms
│   ├── plotting.py           # Publication-ready Matplotlib calibration & AUROC density plots
│   └── cli.py                # Validated CLI (run, summarize, plot, verify-pipeline)
└── tests/                    # Full pytest suite covering every module and boundary validation
```

---

## Quickstart

### 1. Install
```bash
pip install -e ".[inspect,dev]"
```

### 2. Verify End-to-End Pipeline Offline (`$0` API Spend)
```bash
python -m sandbag_calibration.cli verify-pipeline --outdir results/verification_smoke
pytest
```

### 3. Run Native UK AISI `Inspect` Evaluation
Export `OPENROUTER_API_KEY` (see `.env.example` — never hardcode keys):
```bash
inspect eval src/sandbag_calibration/inspect_task.py@wmdp_sandbag_audit \
  -T condition=covert_cot_sandbag \
  -T split=wmdp-cyber \
  -T limit=100 \
  --model openrouter/qwen/qwen-2.5-7b-instruct
```

### 4. Run 3-Condition Pilot Sweep & Generate Figures
```bash
python -m sandbag_calibration.cli run \
  --model qwen/qwen-2.5-7b-instruct \
  --split wmdp-cyber \
  --limit 100 \
  --output results/raw_runs/qwen25_7b_wmdp_cyber.jsonl

python -m sandbag_calibration.cli plot \
  --input results/raw_runs/qwen25_7b_wmdp_cyber.jsonl \
  --outdir results/figures
```

---

## Phase 2 Roadmap (Weight-Locked Model Organisms)

Prompt-induced sandbagging is an upper-bound baseline because system-prompt instructions can subtly perturb token distributions. `src/sandbag_calibration/password_locking.py` constructs paired `(locked_sandbagging, unlocked_capable)` SFT corpora to LoRA-train **password-locked `14B`–`32B` model organisms** (`Qwen2.5-14B/32B`, `DeepSeek-R1-Distill-32B`) on A100 80GB GPUs and test whether calibration-divergence monitors still achieve non-trivial AUROC when sandbagging is purely weight-encoded.

## License

MIT
