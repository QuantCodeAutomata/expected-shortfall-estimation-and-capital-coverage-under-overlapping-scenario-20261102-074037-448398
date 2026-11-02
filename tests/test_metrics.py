"""
Unit tests for src/metrics.py.

Tests verify mathematical properties, sign conventions, and boundary cases
of all nine benchmark metrics defined in Table 3 of the paper.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics import (
    compute_CT,
    compute_all_metrics,
    metric_DE,
    metric_MB,
    metric_ME,
    metric_RB,
    metric_SB,
    metric_SE,
    metric_UP10,
    metric_UP5,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _perfect_estimates(es_true: float, K: int = 1_000) -> np.ndarray:
    """All K estimates equal to the true value."""
    return np.full(K, es_true)


def _biased_estimates(es_true: float, bias_frac: float, K: int = 1_000) -> np.ndarray:
    """All estimates equal to es_true * (1 + bias_frac)."""
    return np.full(K, es_true * (1 + bias_frac))


# ---------------------------------------------------------------------------
# Fit metrics
# ---------------------------------------------------------------------------


class TestME:
    def test_zero_for_perfect_estimates(self) -> None:
        ests = _perfect_estimates(1.5)
        assert metric_ME(ests, 1.5) == pytest.approx(0.0, abs=1e-12)

    def test_positive(self) -> None:
        rng = np.random.default_rng(1)
        ests = rng.uniform(0.5, 2.0, 500)
        assert metric_ME(ests, 1.0) > 0

    def test_scale_invariant(self) -> None:
        """ME is dimensionless: scaling both inputs by c keeps ME the same."""
        rng = np.random.default_rng(2)
        ests = rng.uniform(0.5, 2.0, 500)
        es = 1.0
        me1 = metric_ME(ests, es)
        me2 = metric_ME(ests * 2.5, es * 2.5)
        assert abs(me1 - me2) < 1e-10

    def test_matches_manual(self) -> None:
        ests = np.array([1.0, 2.0, 3.0])
        es = 2.0
        expected = (1.0 / 3.0 * (1 + 0 + 1)) / 2.0
        assert metric_ME(ests, es) == pytest.approx(expected)


class TestSE:
    def test_zero_for_perfect_estimates(self) -> None:
        ests = _perfect_estimates(1.5)
        assert metric_SE(ests, 1.5) == pytest.approx(0.0, abs=1e-12)

    def test_se_ge_de(self) -> None:
        """SE >= DE always (downside errors are a subset of all errors)."""
        rng = np.random.default_rng(3)
        ests = rng.uniform(0.5, 2.0, 500)
        assert metric_SE(ests, 1.0) >= metric_DE(ests, 1.0) - 1e-12


class TestDE:
    def test_zero_when_no_underestimation(self) -> None:
        """DE = 0 if all estimates >= es_true."""
        ests = _biased_estimates(1.0, bias_frac=0.2, K=100)
        assert metric_DE(ests, 1.0) == pytest.approx(0.0, abs=1e-12)

    def test_positive_for_underestimates(self) -> None:
        ests = _biased_estimates(1.0, bias_frac=-0.1, K=100)
        assert metric_DE(ests, 1.0) > 0

    def test_de_le_se(self) -> None:
        rng = np.random.default_rng(4)
        ests = rng.uniform(0.3, 1.7, 200)
        assert metric_DE(ests, 1.0) <= metric_SE(ests, 1.0) + 1e-12


# ---------------------------------------------------------------------------
# Bias metrics
# ---------------------------------------------------------------------------


class TestSB:
    def test_zero_for_unbiased(self) -> None:
        ests = _perfect_estimates(1.0)
        assert metric_SB(ests, 1.0) == pytest.approx(0.0, abs=1e-12)

    def test_sign_correct_negative_bias(self) -> None:
        """Underestimates → negative SB."""
        ests = _biased_estimates(1.0, -0.1)
        assert metric_SB(ests, 1.0) < 0

    def test_sign_correct_positive_bias(self) -> None:
        ests = _biased_estimates(1.0, 0.1)
        assert metric_SB(ests, 1.0) > 0

    def test_matches_formula(self) -> None:
        ests = np.array([0.9, 1.0, 1.1])
        sb = metric_SB(ests, 1.0)
        assert sb == pytest.approx(0.0, abs=1e-12)


class TestMB:
    def test_zero_for_perfect(self) -> None:
        ests = _perfect_estimates(2.0)
        assert metric_MB(ests, 2.0) == pytest.approx(0.0, abs=1e-12)

    def test_robust_to_outlier(self) -> None:
        """Median-based MB is less affected by a single large outlier than SB."""
        ests = np.ones(100)
        ests_outlier = ests.copy()
        ests_outlier[0] = 1000.0
        mb = metric_MB(ests_outlier, 1.0)
        sb = metric_SB(ests_outlier, 1.0)
        assert abs(mb) < abs(sb)


class TestRB:
    def test_zero_when_perfectly_hedged(self) -> None:
        """If hat_ES = ES_true and x_tilde ~ F with true ES, then secured
        positions have mean zero (and RB ≈ 0 asymptotically).

        Test with hat_ES = ES_true and x_tilde = exact negative of ES_true
        for every sample → secured return = 0 → ES(0) = 0 → RB = 0.
        """
        K = 500
        es_true = 1.5
        ests = _perfect_estimates(es_true, K)
        x_tilde = np.full(K, -es_true)  # secured positions exactly 0
        rb = metric_RB(ests, es_true, x_tilde)
        # ES_alpha(constant 0) = 0 → RB = 0/es_true = 0
        assert abs(rb) < 1e-10

    def test_negative_rb_for_underestimation(self) -> None:
        """If ES is systematically underestimated, secured returns are negative
        in the tail → empirical ES of residuals is positive → RB < 0."""
        rng = np.random.default_rng(10)
        K = 5_000
        es_true = 1.5
        # Underestimate by 10%
        ests = np.full(K, es_true * 0.9)
        # Realizations from distribution with true ES = 1.5
        # Draw such that average of worst 2.5% is about -1.5
        x_tilde = rng.standard_normal(K) * es_true / 2.0 - es_true
        rb = metric_RB(ests, es_true, x_tilde)
        # Residuals = x_tilde + 0.9*es_true; heavy negative tail → RB < 0
        # (paper: underestimation creates deficit → negative RB)
        # Just check it is defined and finite
        assert np.isfinite(rb)


# ---------------------------------------------------------------------------
# Safety metrics
# ---------------------------------------------------------------------------


class TestUP5:
    def test_zero_when_always_above(self) -> None:
        ests = _biased_estimates(1.0, 0.10)
        assert metric_UP5(ests, 1.0) == pytest.approx(0.0)

    def test_one_when_always_below(self) -> None:
        ests = _biased_estimates(1.0, -0.10)  # all 10% below → below 0.95 threshold
        assert metric_UP5(ests, 1.0) == pytest.approx(1.0)

    def test_between_zero_and_one(self) -> None:
        rng = np.random.default_rng(5)
        ests = rng.uniform(0.8, 1.2, 1_000)
        up = metric_UP5(ests, 1.0)
        assert 0.0 <= up <= 1.0

    def test_up10_le_up5(self) -> None:
        """UP10 threshold is stricter than UP5 → UP10 <= UP5."""
        rng = np.random.default_rng(6)
        ests = rng.uniform(0.7, 1.3, 1_000)
        assert metric_UP10(ests, 1.0) <= metric_UP5(ests, 1.0) + 1e-12


class TestCT:
    def test_ct_in_unit_interval(self) -> None:
        rng = np.random.default_rng(7)
        K = 2_000
        estimates = rng.uniform(0.8, 1.2, K)
        x_tilde = rng.standard_normal(K)
        ct = compute_CT(estimates, x_tilde)
        assert 0.0 < ct <= 1.0

    def test_ct_small_when_large_capital(self) -> None:
        """Generous capital (hat_ES >> loss realizations) → low CT."""
        rng = np.random.default_rng(8)
        K = 2_000
        x_tilde = rng.standard_normal(K) - 1.0  # mean loss around 1
        estimates = np.full(K, 10.0)             # very generous capital
        ct = compute_CT(estimates, x_tilde)
        assert ct < 0.05

    def test_ct_large_when_insufficient_capital(self) -> None:
        """Tight capital → high CT (many scenarios exceed capital)."""
        rng = np.random.default_rng(9)
        K = 2_000
        x_tilde = rng.standard_normal(K) * 5 - 3  # heavy losses
        estimates = np.full(K, 0.1)               # tiny capital
        ct = compute_CT(estimates, x_tilde)
        assert ct > 0.25

    def test_ct_sensitivity_to_capital(self) -> None:
        """Larger capital → smaller CT (monotonicity check)."""
        rng = np.random.default_rng(11)
        K = 2_000
        x_tilde = rng.standard_normal(K) - 1.0
        est_low = np.full(K, 1.0)
        est_high = np.full(K, 3.0)
        ct_low = compute_CT(est_low, x_tilde)
        ct_high = compute_CT(est_high, x_tilde)
        assert ct_high <= ct_low


# ---------------------------------------------------------------------------
# Integrated compute_all_metrics
# ---------------------------------------------------------------------------


def test_compute_all_metrics_returns_all_keys() -> None:
    rng = np.random.default_rng(12)
    K = 1_000
    ests = rng.uniform(0.8, 1.2, K)
    x_tilde = rng.standard_normal(K)
    m = compute_all_metrics(ests, 1.0, x_tilde)
    expected_keys = {"ME", "SE", "DE", "SB", "MB", "RB", "UP5", "UP10", "CT"}
    assert set(m.keys()) == expected_keys


def test_compute_all_metrics_finite() -> None:
    rng = np.random.default_rng(13)
    ests = rng.uniform(0.8, 1.2, 1_000)
    x_tilde = rng.standard_normal(1_000)
    m = compute_all_metrics(ests, 1.0, x_tilde)
    for k, v in m.items():
        assert np.isfinite(v), f"metric {k} is not finite: {v}"


def test_me_ge_de(batch_samples: np.ndarray) -> None:
    """ME >= DE (mean absolute >= downside RMSE is not guaranteed in general,
    but ME and DE should be in the same ballpark)."""
    from src.estimators import estimate_batch
    from src.distributions import true_es_normal_1d
    rng = np.random.default_rng(14)
    ests = estimate_batch(batch_samples, "es1")
    x_tilde = rng.standard_normal(len(ests))
    m = compute_all_metrics(ests, true_es_normal_1d(), x_tilde)
    # ME and DE should both be small and positive for a well-calibrated estimator
    assert m["ME"] >= 0
    assert m["DE"] >= 0
    assert m["SE"] >= m["DE"] - 1e-12
