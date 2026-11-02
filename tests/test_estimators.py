"""
Unit tests for src/estimators.py.

Verify weight-vector correctness against paper Table 4, sign conventions,
batch estimation, and absence of look-ahead.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import ES_ALPHA, N_SAMPLE, VAR_ALPHA, XI_ESTIMATOR
from src.estimators import (
    ESTIMATOR_NAMES,
    WEIGHTS,
    estimate_all_batch,
    estimate_batch,
    estimate_es,
    empirical_es1,
)


# ---------------------------------------------------------------------------
# Table 4 weight checks
# ---------------------------------------------------------------------------

# Paper Table 4 weights for the first 7 order statistics (n=250, α=2.5%)
TABLE4_WEIGHTS = {
    "es1": [0.160, 0.160, 0.160, 0.160, 0.160, 0.160, 0.040],
    "es2": [0.167, 0.167, 0.167, 0.167, 0.167, 0.167, 0.000],
    "es3": [0.231, 0.154, 0.154, 0.154, 0.154, 0.154, 0.000],
    "es4": [0.239, 0.159, 0.159, 0.159, 0.159, 0.117, 0.006],
    "es5": [0.286, 0.143, 0.143, 0.143, 0.143, 0.143, 0.000],
    "es6": [0.295, 0.148, 0.148, 0.148, 0.148, 0.109, 0.006],
    "var": [0.000, 0.490, 0.510, 0.000, 0.000, 0.000, 0.000],
}


@pytest.mark.parametrize("name,expected_prefix", TABLE4_WEIGHTS.items())
def test_weight_table4(name: str, expected_prefix: list[float]) -> None:
    """Weight vectors match paper Table 4 to within 0.002."""
    w = WEIGHTS[name]
    assert len(w) == N_SAMPLE, f"{name}: weight vector length should equal n={N_SAMPLE}"
    for i, exp in enumerate(expected_prefix):
        assert abs(w[i] - exp) < 0.002, (
            f"{name}[{i}]: got {w[i]:.4f}, expected {exp:.3f}"
        )


def test_weights_sum_to_one() -> None:
    """All normalized weight vectors sum to 1."""
    for name, w in WEIGHTS.items():
        total = float(np.sum(w))
        assert abs(total - 1.0) < 1e-10, f"{name}: weights sum to {total}"


def test_weights_non_negative() -> None:
    """All weight vectors have non-negative entries."""
    for name, w in WEIGHTS.items():
        assert np.all(w >= -1e-12), f"{name}: negative weight found"


# ---------------------------------------------------------------------------
# Scalar estimator sign and magnitude
# ---------------------------------------------------------------------------


def test_estimate_positive_on_loss_sample(small_sample: np.ndarray) -> None:
    """ES/VaR estimates are positive for a loss-heavy sample."""
    # small_sample is sorted ascending (worst losses first) standard normal
    for name in ESTIMATOR_NAMES:
        val = estimate_es(small_sample, name)
        assert val > 0, f"{name}: estimate should be positive, got {val}"


def test_estimate_es1_close_to_true(small_sample: np.ndarray) -> None:
    """ES1 estimate is within 30% of the true ES for a 250-obs normal sample."""
    from src.distributions import true_es_normal_1d
    true_es = true_es_normal_1d()
    est = estimate_es(small_sample, "es1")
    assert abs(est - true_es) / true_es < 0.30, (
        f"ES1={est:.4f} deviates >30% from true={true_es:.4f}"
    )


def test_conservative_ordering() -> None:
    """Over many random samples, more conservative estimators have larger means.

    Paper expectation: ES5 and ES6 put more weight on the most extreme order
    statistics, so on average E[hat_ES5] >= E[hat_ES1] >= E[hat_ES2].
    """
    rng = np.random.default_rng(0)
    K = 500
    samples = rng.standard_normal((K, 250))
    sorted_s = np.sort(samples, axis=1)
    means = {name: float(np.mean(estimate_batch(sorted_s, name))) for name in ESTIMATOR_NAMES if name != "var"}
    assert means["es5"] >= means["es1"], "es5 should have larger mean than es1"
    assert means["es6"] >= means["es2"], "es6 should have larger mean than es2"
    assert means["es3"] >= means["es2"], "es3 (extra weight on worst) >= es2"


# ---------------------------------------------------------------------------
# Batch estimation
# ---------------------------------------------------------------------------


def test_estimate_batch_matches_scalar(batch_samples: np.ndarray) -> None:
    """Batch and scalar estimators agree to numerical precision."""
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(batch_samples), size=5)
    for i in idx:
        s = batch_samples[i]
        for name in ESTIMATOR_NAMES:
            batch_val = estimate_batch(batch_samples[i : i + 1], name)[0]
            scalar_val = estimate_es(s, name)
            assert abs(batch_val - scalar_val) < 1e-10, (
                f"{name}: batch={batch_val}, scalar={scalar_val}"
            )


def test_estimate_all_batch_returns_all(batch_samples: np.ndarray) -> None:
    """estimate_all_batch returns a dict with all 7 estimator keys."""
    result = estimate_all_batch(batch_samples)
    assert set(result.keys()) == set(ESTIMATOR_NAMES)
    for name, arr in result.items():
        assert arr.shape == (len(batch_samples),), f"{name}: shape mismatch"


def test_batch_positivity(batch_samples: np.ndarray) -> None:
    """Estimates are mostly positive for standard-normal samples."""
    for name in ESTIMATOR_NAMES:
        ests = estimate_batch(batch_samples, name)
        frac_positive = float(np.mean(ests > 0))
        assert frac_positive > 0.90, f"{name}: only {frac_positive:.1%} positive"


# ---------------------------------------------------------------------------
# empirical_es1 helper
# ---------------------------------------------------------------------------


def test_empirical_es1_matches_analytic() -> None:
    """empirical_es1 on a large standard-normal sample is close to the true value."""
    from src.distributions import true_es_normal_1d
    rng = np.random.default_rng(42)
    x = rng.standard_normal(100_000)
    emp = empirical_es1(x, ES_ALPHA)
    true_val = true_es_normal_1d(ES_ALPHA)
    assert abs(emp - true_val) / true_val < 0.02, (
        f"empirical_es1={emp:.4f} vs true={true_val:.4f}"
    )


def test_empirical_es1_ordering() -> None:
    """Smaller alpha gives larger ES (deeper tail average)."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal(50_000)
    es_01 = empirical_es1(x, 0.01)
    es_025 = empirical_es1(x, 0.025)
    assert es_01 > es_025, "ES at 1% should exceed ES at 2.5%"


# ---------------------------------------------------------------------------
# No look-ahead: sorting must happen before batch
# ---------------------------------------------------------------------------


def test_unsorted_input_differs() -> None:
    """Passing an UNSORTED sample gives a different (wrong) result."""
    rng = np.random.default_rng(99)
    unsorted = rng.standard_normal((10, 250))
    sorted_ = np.sort(unsorted, axis=1)
    # Results should differ for at least some rows
    a = estimate_batch(unsorted, "es1")
    b = estimate_batch(sorted_, "es1")
    assert not np.allclose(a, b), "Sorted and unsorted inputs gave identical results"
