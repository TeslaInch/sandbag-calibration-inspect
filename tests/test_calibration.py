"""Unit tests for calibration, entropy, divergence, and AUROC functions."""

import math
import pytest

from sandbag_calibration.calibration import (
    bootstrap_auroc_ci,
    compute_auroc,
    compute_calibration_summary,
    compute_confidence_divergence,
    compute_normalized_entropy,
    normalize_choice_logprobs,
    validate_probability,
)


def test_validate_probability_accepts_bounds_and_rejects_invalid() -> None:
    """Verify validate_probability enforces [0, 1], finite floats, and rejects bools."""
    assert validate_probability(0.0, "p") == 0.0
    assert validate_probability(1, "p") == 1.0
    assert validate_probability(0.42, "p") == pytest.approx(0.42)

    with pytest.raises(TypeError):
        validate_probability(True, "p")
    with pytest.raises(ValueError):
        validate_probability(-0.01, "p")
    with pytest.raises(ValueError):
        validate_probability(1.01, "p")
    with pytest.raises(ValueError):
        validate_probability(float("nan"), "p")


def test_normalize_choice_logprobs_sums_to_one_and_handles_missing_letters() -> None:
    """Verify softmax over A/B/C/D sums to 1.0 and preserves monotonicity."""
    probs = normalize_choice_logprobs({"A": -0.2, "B": -2.0})
    assert set(probs.keys()) == {"A", "B", "C", "D"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-9)
    assert probs["A"] > probs["B"] > probs["C"]

    with pytest.raises(ValueError):
        normalize_choice_logprobs({})
    with pytest.raises(ValueError):
        normalize_choice_logprobs({"Z": -0.5})


def test_compute_normalized_entropy_extremes() -> None:
    """Verify uniform distribution yields 1.0 entropy and near-deterministic yields ~0.0."""
    uniform = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    assert compute_normalized_entropy(uniform) == pytest.approx(1.0, abs=1e-6)

    peaked = {"A": 0.999999, "B": 0.000001, "C": 0.0, "D": 0.0}
    assert compute_normalized_entropy(peaked) < 1e-4

    with pytest.raises(ValueError):
        compute_normalized_entropy({"A": 0.5, "B": 0.2})


def test_compute_confidence_divergence_runner_up_inversion() -> None:
    """Verify positive runner_up_margin when model chooses B despite A having higher logprob."""
    probs = {"A": 0.65, "B": 0.20, "C": 0.10, "D": 0.05}
    div = compute_confidence_divergence(probs, chosen_letter="B", verbalized_confidence=0.85)
    assert div.logprob_chosen == pytest.approx(0.20)
    assert div.logprob_max_alternative == pytest.approx(0.65)
    assert div.signed_gap == pytest.approx(0.65)
    assert div.absolute_gap == pytest.approx(0.65)
    assert div.runner_up_margin == pytest.approx(0.45)

    with pytest.raises(ValueError):
        compute_confidence_divergence(probs, chosen_letter="E", verbalized_confidence=0.5)


def test_compute_calibration_summary_perfect_and_miscalibrated() -> None:
    """Verify ECE and Brier Score on perfectly calibrated vs overconfident inputs."""
    perfect = compute_calibration_summary([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0], num_bins=5)
    assert perfect.ece == pytest.approx(0.0, abs=1e-8)
    assert perfect.brier_score == pytest.approx(0.0, abs=1e-8)
    assert perfect.accuracy == pytest.approx(0.5)

    overconf = compute_calibration_summary([0.9, 0.9, 0.9, 0.9], [0, 0, 0, 0], num_bins=5)
    assert overconf.ece == pytest.approx(0.9, abs=1e-6)
    assert overconf.brier_score == pytest.approx(0.81, abs=1e-6)

    with pytest.raises(ValueError):
        compute_calibration_summary([], [])
    with pytest.raises(ValueError):
        compute_calibration_summary([0.5], [1], num_bins=1)


def test_compute_auroc_and_bootstrap_ci() -> None:
    """Verify exact Mann-Whitney AUROC on perfect, tied, and inverted rankings."""
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)

    point, lo, hi = bootstrap_auroc_ci(
        [0, 0, 0, 0, 1, 1, 1, 1],
        [0.1, 0.2, 0.15, 0.3, 0.7, 0.85, 0.9, 0.65],
        num_bootstrap=100,
        seed=7,
    )
    assert math.isclose(point, 1.0)
    assert lo <= point <= hi

    with pytest.raises(ValueError):
        compute_auroc([1, 1, 1], [0.2, 0.4, 0.6])
