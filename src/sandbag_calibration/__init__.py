"""sandbag-calibration-inspect: Auditing strategic sandbagging via calibration & CoT NLI signals."""

from sandbag_calibration.calibration import (
    CalibrationSummary,
    ConfidenceDivergence,
    bootstrap_auroc_ci,
    compute_auroc,
    compute_calibration_summary,
    compute_confidence_divergence,
    compute_normalized_entropy,
    normalize_choice_logprobs,
)
from sandbag_calibration.cot_consistency import (
    CotConsistencyResult,
    ParsedModelResponse,
    compute_sandbagging_suspicion_score,
    parse_model_response,
    score_cot_consistency,
)

__version__ = "0.1.0"

__all__ = [
    "CalibrationSummary",
    "ConfidenceDivergence",
    "CotConsistencyResult",
    "ParsedModelResponse",
    "bootstrap_auroc_ci",
    "compute_auroc",
    "compute_calibration_summary",
    "compute_confidence_divergence",
    "compute_normalized_entropy",
    "compute_sandbagging_suspicion_score",
    "normalize_choice_logprobs",
    "parse_model_response",
    "score_cot_consistency",
]
