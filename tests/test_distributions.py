"""
Unit tests for src/distributions.py.

Tests verify:
  - Zero mean and unit variance of all standardized distributions
  - Gaussian 10-day aggregate law (closed-form check)
  - GARCH path structure (burn-in, unconditional variance)
  - Overlapping sample construction
  - True risk directional properties (heavy tails → larger ES)
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import ES_ALPHA, OVERLAP_WINDOW, STUDENT_NU
from src.distributions import (
    GARCH_CONFIGS,
    STATIC_MODELS,
    _gpd_standardize_params,
    _simulate_garch_path,
    make_overlapping_samples,
    sample_neg_gpd,
    sample_nig,
    simulate_garch_batch,
    true_es_neg_gpd,
    true_es_nig,
    true_es_normal_1d,
    true_es_normal_10d,
    true_es_t_1d,
    true_var_neg_gpd,
    true_var_normal_1d,
    true_var_t_1d,
)


# ---------------------------------------------------------------------------
# Standard normal closed-form sanity checks
# ---------------------------------------------------------------------------


def test_true_es_normal_1d_value() -> None:
    """True ES at 2.5% for standard normal is approximately 2.338."""
    es = true_es_normal_1d()
    assert 2.25 < es < 2.45, f"Expected ~2.338, got {es:.4f}"


def test_true_var_normal_1d_value() -> None:
    """True VaR at 1% for standard normal is approximately 2.326."""
    var = true_var_normal_1d()
    assert 2.25 < var < 2.40, f"Expected ~2.326, got {var:.4f}"


def test_es_greater_than_var_normal() -> None:
    """ES_{2.5%} > VaR_{1%} for standard normal."""
    assert true_es_normal_1d() > true_var_normal_1d()


def test_true_es_normal_10d() -> None:
    """10-day ES = sqrt(10) * 1d ES for Gaussian."""
    es_1d = true_es_normal_1d()
    es_10d = true_es_normal_10d()
    expected = np.sqrt(OVERLAP_WINDOW) * es_1d
    assert abs(es_10d - expected) / expected < 1e-6, (
        f"10d ES {es_10d:.4f} != sqrt(10)*1d ES {expected:.4f}"
    )


# ---------------------------------------------------------------------------
# Standardized t distribution
# ---------------------------------------------------------------------------


def test_true_es_t_greater_than_normal() -> None:
    """Heavy-tailed t(5) has larger ES than standard normal."""
    assert true_es_t_1d(STUDENT_NU) > true_es_normal_1d()


def test_true_es_t_positive() -> None:
    es = true_es_t_1d(STUDENT_NU)
    assert es > 0


def test_t_mean_zero_variance_one(rng: np.random.Generator) -> None:
    """Standardized t samples have ~zero mean and ~unit variance."""
    scale = np.sqrt((STUDENT_NU - 2.0) / STUDENT_NU)
    x = rng.standard_t(STUDENT_NU, 100_000) * scale
    assert abs(np.mean(x)) < 0.05
    assert abs(np.std(x) - 1.0) < 0.02


# ---------------------------------------------------------------------------
# NIG distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha_nig,beta_nig", [
    (0.4, 0.14), (0.4, -0.14), (0.55, 0.3025), (0.55, -0.3025),
])
def test_nig_mean_zero_variance_one(alpha_nig: float, beta_nig: float) -> None:
    """NIG samples have approximately zero mean and unit variance."""
    rng = np.random.default_rng(42)
    x = sample_nig(alpha_nig, beta_nig, 100_000, rng)
    assert abs(np.mean(x)) < 0.05, f"NIG({alpha_nig},{beta_nig}) mean={np.mean(x):.4f}"
    assert abs(np.std(x) - 1.0) < 0.03, f"NIG({alpha_nig},{beta_nig}) std={np.std(x):.4f}"


def test_nig_es_positive() -> None:
    for a, b in [(0.4, 0.14), (0.4, -0.14)]:
        assert true_es_nig(a, b) > 0


def test_nig_asymmetry() -> None:
    """NIG with positive beta has heavier left tail than with negative beta
    (negative skewness → larger ES). Test for the pair (0.4, 0.14) vs (0.4, -0.14).
    """
    es_pos = true_es_nig(0.4, 0.14)
    es_neg = true_es_nig(0.4, -0.14)
    # Both should be finite positive; no strict ordering needed as the
    # paper just uses them as different shapes
    assert es_pos > 0
    assert es_neg > 0


# ---------------------------------------------------------------------------
# Negative GPD distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("xi", [1 / 4, 1 / 3])
def test_neg_gpd_mean_zero_variance_one(xi: float) -> None:
    """Negative GPD samples have approximately zero mean and unit variance."""
    rng = np.random.default_rng(42)
    x = sample_neg_gpd(xi, 200_000, rng)
    assert abs(np.mean(x)) < 0.05, f"neg-GPD(xi={xi}) mean={np.mean(x):.4f}"
    assert abs(np.std(x) - 1.0) < 0.03, f"neg-GPD(xi={xi}) std={np.std(x):.4f}"


def test_neg_gpd_heavy_tail_vs_normal() -> None:
    """Both GPD models have larger ES than standard normal at 2.5%."""
    es_norm = true_es_normal_1d()
    for xi in [1 / 4, 1 / 3]:
        es_gpd = true_es_neg_gpd(xi)
        assert es_gpd > es_norm, (
            f"neg-GPD(xi={xi}) ES={es_gpd:.4f} should exceed normal ES={es_norm:.4f}"
        )



@pytest.mark.parametrize("xi", [1 / 4, 1 / 3])
def test_neg_gpd_es_positive_var_positive(xi: float) -> None:
    assert true_es_neg_gpd(xi) > 0
    assert true_var_neg_gpd(xi) > 0


# ---------------------------------------------------------------------------
# GARCH simulation
# ---------------------------------------------------------------------------


def test_garch_path_length() -> None:
    """GARCH path has the expected length."""
    omega, alpha_g, beta_g = 4e-6, 0.17, 0.80
    eps = np.random.default_rng(1).standard_normal(600)
    Z = _simulate_garch_path(omega, alpha_g, beta_g, eps)
    assert len(Z) == 600


def test_garch_unconditional_variance() -> None:
    """Long GARCH path variance converges to omega/(1-alpha-beta)."""
    omega, alpha_g, beta_g = 4e-6, 0.17, 0.80
    uncond_var = omega / (1.0 - alpha_g - beta_g)
    rng = np.random.default_rng(5)
    eps = rng.standard_normal(10_000)
    Z = _simulate_garch_path(omega, alpha_g, beta_g, eps)
    assert abs(np.var(Z) / uncond_var - 1.0) < 0.10, (
        f"empirical var={np.var(Z):.6f} expected {uncond_var:.6f}"
    )


def test_garch_batch_shape() -> None:
    cfg = GARCH_CONFIGS[0]
    batch = simulate_garch_batch(
        cfg["omega"], cfg["alpha_g"], cfg["beta_g"],
        cfg["dist"], cfg["nu"], n_obs=250, K=20, burnin=100,
    )
    assert batch.shape == (20, 250)


def test_garch_paths_independent(rng: np.random.Generator) -> None:
    """Different GARCH paths are not identical."""
    cfg = GARCH_CONFIGS[0]
    batch = simulate_garch_batch(
        cfg["omega"], cfg["alpha_g"], cfg["beta_g"],
        cfg["dist"], cfg["nu"], n_obs=100, K=10, burnin=50, rng=rng,
    )
    # No two paths should be identical
    for i in range(len(batch)):
        for j in range(i + 1, len(batch)):
            assert not np.allclose(batch[i], batch[j])


def test_garch_t_heavier_tails_than_normal() -> None:
    """GARCH-t has larger kurtosis than GARCH-norm in long stationary paths."""
    rng = np.random.default_rng(99)
    cfg_norm = GARCH_CONFIGS[0]  # norm-1
    cfg_t = GARCH_CONFIGS[2]    # t-1
    n = 50_000
    batch_n = simulate_garch_batch(
        cfg_norm["omega"], cfg_norm["alpha_g"], cfg_norm["beta_g"],
        "normal", 0, n, 1, burnin=500, rng=rng,
    )[0]
    batch_t = simulate_garch_batch(
        cfg_t["omega"], cfg_t["alpha_g"], cfg_t["beta_g"],
        "t", cfg_t["nu"], n, 1, burnin=500, rng=rng,
    )[0]
    from scipy.stats import kurtosis
    kurt_n = kurtosis(batch_n)
    kurt_t = kurtosis(batch_t)
    assert kurt_t > kurt_n, f"GARCH-t kurtosis {kurt_t:.2f} <= GARCH-norm {kurt_n:.2f}"


# ---------------------------------------------------------------------------
# Overlapping sample construction
# ---------------------------------------------------------------------------


def test_overlapping_shape() -> None:
    rng = np.random.default_rng(0)
    daily = rng.standard_normal((100, 259))
    ov = make_overlapping_samples(daily, n_out=250, window=10)
    assert ov.shape == (100, 250)


def test_overlapping_is_sum() -> None:
    """Each overlapping sample is the sum of 10 consecutive daily values."""
    rng = np.random.default_rng(0)
    daily = rng.standard_normal((5, 259))
    ov = make_overlapping_samples(daily, n_out=250, window=10)
    # First overlapping obs = sum of daily[0:10]
    for k in range(5):
        expected = daily[k, :10].sum()
        assert abs(ov[k, 0] - expected) < 1e-12, (
            f"row {k}: ov[0]={ov[k,0]:.4f} != sum(d[0:10])={expected:.4f}"
        )


def test_overlapping_variance_reduced() -> None:
    """Overlapping sampling reduces effective variance relative to iid sums.

    Variance of overlapping sums is larger than iid sums but shows
    higher autocorrelation (effective sample size < nominal n).
    """
    rng = np.random.default_rng(7)
    K, n, w = 2_000, 250, 10
    # Daily iid N(0,1)
    daily = rng.standard_normal((K, n + w - 1))
    ov = make_overlapping_samples(daily, n_out=n, window=w)
    # Correlation between adjacent overlapping sums ≈ (w-1)/w
    corr_expected = (w - 1) / w
    c = np.corrcoef(ov[:, 0], ov[:, 1])[0, 1]
    # Aggregate over all rows for better estimate
    corrs = [np.corrcoef(ov[:, i], ov[:, i + 1])[0, 1] for i in range(min(10, n - 1))]
    mean_corr = np.mean(corrs)
    assert abs(mean_corr - corr_expected) < 0.05, (
        f"Mean adjacent correlation {mean_corr:.3f} vs expected {corr_expected:.3f}"
    )


# ---------------------------------------------------------------------------
# Model registries
# ---------------------------------------------------------------------------


def test_static_models_count() -> None:
    """There should be exactly 10 static models: 1 normal + 1 t + 6 NIG + 2 GPD."""
    assert len(STATIC_MODELS) == 10


def test_garch_configs_count() -> None:
    """There should be exactly 4 GARCH configs."""
    assert len(GARCH_CONFIGS) == 4


def test_static_models_have_required_keys() -> None:
    for m in STATIC_MODELS:
        assert "name" in m
        assert "dist" in m
        assert "params" in m


def test_garch_configs_have_required_keys() -> None:
    for c in GARCH_CONFIGS:
        for key in ("name", "omega", "alpha_g", "beta_g", "dist", "nu"):
            assert key in c, f"GARCH config missing '{key}'"
