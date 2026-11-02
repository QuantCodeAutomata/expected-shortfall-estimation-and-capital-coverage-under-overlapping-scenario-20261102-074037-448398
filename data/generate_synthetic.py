"""
Synthetic P&L sample generator for the Monte Carlo simulation (exp1).

Wraps src/distributions.py to produce batched learning samples and
out-of-sample realizations for a given model configuration and scheme.
"""

from __future__ import annotations

import numpy as np

from src.config import (
    GARCH_BURNIN,
    MC_SEED_BASE,
    N_SAMPLE,
    OVERLAP_WINDOW,
)
from src.distributions import (
    sample_neg_gpd,
    sample_nig,
    simulate_garch_batch,
    make_overlapping_samples,
)


def _draw_static_1d(model: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n i.i.d. 1-day observations from a static model."""
    dist = model["dist"]
    p = model["params"]
    if dist == "normal":
        return rng.standard_normal(n)
    elif dist == "t":
        nu = p["nu"]
        scale = np.sqrt((nu - 2.0) / nu)
        return rng.standard_t(nu, size=n) * scale
    elif dist == "nig":
        return sample_nig(p["alpha_nig"], p["beta_nig"], n, rng)
    elif dist == "neg_gpd":
        return sample_neg_gpd(p["xi"], n, rng)
    else:
        raise ValueError(f"Unknown static distribution '{dist}'")


def generate_static_batch(
    model: dict,
    K: int,
    scheme: str,
    n: int = N_SAMPLE,
    window: int = OVERLAP_WINDOW,
    seed_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate K learning samples for a static model.

    Parameters
    ----------
    model : model dict from STATIC_MODELS list
    K : number of MC replications
    scheme : 'nonoverlap' or 'overlap'
    n : learning sample size
    window : overlapping window length
    seed_offset : offset added to MC_SEED_BASE for reproducibility

    Returns
    -------
    (samples, x_tilde) where
      samples : shape (K, n) — the learning samples
      x_tilde : shape (K,)  — independent out-of-sample 1-d realizations
    """
    rng = np.random.default_rng(MC_SEED_BASE + seed_offset)

    if scheme == "nonoverlap":
        samples = np.array(
            [_draw_static_1d(model, n, rng) for _ in range(K)]
        )
    else:  # overlap: draw n + window - 1 daily observations, form rolling sums
        daily = np.array(
            [_draw_static_1d(model, n + window - 1, rng) for _ in range(K)]
        )
        samples = make_overlapping_samples(daily, n_out=n, window=window)

    # Out-of-sample realizations (independent of learning samples)
    # Under the 1-day marginal law for non-overlap; 10-day aggregate for overlap
    if scheme == "nonoverlap":
        x_tilde = _draw_static_1d(model, K, rng)
    else:
        daily_oos = _draw_static_1d(model, K * window, rng)
        x_tilde = daily_oos.reshape(K, window).sum(axis=1)

    return samples, x_tilde


def generate_garch_batch(
    cfg: dict,
    K: int,
    scheme: str,
    n: int = N_SAMPLE,
    window: int = OVERLAP_WINDOW,
    burnin: int = GARCH_BURNIN,
    seed_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate K learning samples from a GARCH model.

    Parameters
    ----------
    cfg : GARCH config dict from GARCH_CONFIGS
    K : number of MC replications
    scheme : 'nonoverlap' or 'overlap'
    n : target learning sample size
    window : overlapping window for overlap scheme
    burnin : burn-in observations discarded per path
    seed_offset : reproducibility offset

    Returns
    -------
    (samples, x_tilde) — shapes (K, n) and (K,)
    """
    rng = np.random.default_rng(MC_SEED_BASE + seed_offset)
    omega = cfg["omega"]
    alpha_g = cfg["alpha_g"]
    beta_g = cfg["beta_g"]
    dist = cfg["dist"]
    nu = cfg["nu"]

    if scheme == "nonoverlap":
        samples = simulate_garch_batch(
            omega, alpha_g, beta_g, dist, nu, n, K,
            burnin=burnin, rng=rng,
        )
    else:
        # Need window-1 extra observations per path for rolling sums
        raw = simulate_garch_batch(
            omega, alpha_g, beta_g, dist, nu, n + window - 1, K,
            burnin=burnin, rng=rng,
        )
        samples = make_overlapping_samples(raw, n_out=n, window=window)

    # Out-of-sample: independent 1-day stationary draws from separate paths
    if scheme == "nonoverlap":
        oos_paths = simulate_garch_batch(
            omega, alpha_g, beta_g, dist, nu, 1, K,
            burnin=burnin, rng=rng,
        )
        x_tilde = oos_paths[:, 0]
    else:
        oos_paths = simulate_garch_batch(
            omega, alpha_g, beta_g, dist, nu, window, K,
            burnin=burnin, rng=rng,
        )
        x_tilde = oos_paths.sum(axis=1)

    return samples, x_tilde
