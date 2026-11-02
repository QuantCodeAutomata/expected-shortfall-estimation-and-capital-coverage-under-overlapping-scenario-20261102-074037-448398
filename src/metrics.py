"""
Nine benchmark metrics from Table 3 of the paper.

Fit:   ME, SE, DE
Bias:  SB, MB, RB
Safety: UP5, UP10, CT

All functions accept arrays of K capital estimates and the true risk target ES_true,
together with optional arrays of out-of-sample realizations x_tilde for RB and CT.
"""

from __future__ import annotations

import numpy as np

from src.config import CT_GRID_N, ES_ALPHA, UP_THRESHOLD_5, UP_THRESHOLD_10
from src.estimators import empirical_es1

# ---------------------------------------------------------------------------
# Fit metrics
# ---------------------------------------------------------------------------


def metric_ME(estimates: np.ndarray, es_true: float) -> float:
    """Mean absolute error (ME), paper Table 3.

    ME = [ (1/K) sum_k |hat_ES(x_k) - ES| ] / ES
    """
    return float(np.mean(np.abs(estimates - es_true)) / es_true)


def metric_SE(estimates: np.ndarray, es_true: float) -> float:
    """Root mean-squared error (SE), paper Table 3.

    SE = sqrt[ (1/K) sum_k (hat_ES(x_k) - ES)^2 ] / ES
    """
    return float(np.sqrt(np.mean((estimates - es_true) ** 2)) / es_true)


def metric_DE(estimates: np.ndarray, es_true: float) -> float:
    """Downside root mean-squared error (DE), paper Table 3.

    DE = sqrt[ (1/K) sum_k (hat_ES(x_k) - ES)_-^2 ] / ES
    where y_- = max(-y, 0) is the negative part.
    """
    neg_part = np.maximum(es_true - estimates, 0.0)  # negative part of (hat-true)
    return float(np.sqrt(np.mean(neg_part ** 2)) / es_true)


# ---------------------------------------------------------------------------
# Bias metrics
# ---------------------------------------------------------------------------


def metric_SB(estimates: np.ndarray, es_true: float) -> float:
    """Sample bias (SB), paper Table 3.

    SB = (1/K) sum_k [hat_ES(x_k)/ES] - 1
    """
    return float(np.mean(estimates) / es_true - 1.0)


def metric_MB(estimates: np.ndarray, es_true: float) -> float:
    """Median bias (MB), paper Table 3.

    MB = median_k[hat_ES(x_k)] / ES - 1
    """
    return float(np.median(estimates) / es_true - 1.0)


def metric_RB(
    estimates: np.ndarray,
    es_true: float,
    x_tilde: np.ndarray,
    alpha: float = ES_ALPHA,
) -> float:
    """Residual bias (RB), paper Table 3.

    RB = - hat_ES_{alpha,K}^1( (x_tilde_k + hat_ES(x_k))_{k=1}^K ) / ES

    Secured positions r_k = x_tilde_k + hat_ES(x_k).
    Empirical ES at alpha applied to the K secured positions using estimator #1.
    """
    residuals = x_tilde + estimates  # secured return for each k
    rb_num = empirical_es1(residuals, alpha)
    return float(-rb_num / es_true)


# ---------------------------------------------------------------------------
# Safety metrics
# ---------------------------------------------------------------------------


def metric_UP5(estimates: np.ndarray, es_true: float) -> float:
    """Underprovision probability at 5 % (UP_5), paper Table 3.

    UP_5 = P(hat_ES < 0.95 * ES)
    """
    return float(np.mean(estimates < UP_THRESHOLD_5 * es_true))


def metric_UP10(estimates: np.ndarray, es_true: float) -> float:
    """Underprovision probability at 10 % (UP_10), paper Table 3.

    UP_10 = P(hat_ES < 0.90 * ES)
    """
    return float(np.mean(estimates < UP_THRESHOLD_10 * es_true))


def compute_CT(
    estimates: np.ndarray,
    x_tilde: np.ndarray,
    alpha: float = ES_ALPHA,
    n_grid: int = CT_GRID_N,
) -> float:
    """Safe confidence threshold CT, paper Table 3.

    CT = inf{ beta in (0,1) : hat_ES_{beta,K}^1( (x_tilde_k + hat_ES(x_k)) ) <= 0 }

    Implementation: sort secured returns and sweep beta grid from 0 upward
    until empirical ES^1_beta(secured) <= 0.

    Parameters
    ----------
    estimates : K capital estimates (positive)
    x_tilde : K independent out-of-sample realizations
    alpha : not used here; kept for interface consistency
    n_grid : number of beta grid points

    Returns
    -------
    CT value in (0, 1); returns 1.0 if ES never reaches zero.
    """
    residuals = np.sort(x_tilde + estimates)  # secured returns, ascending
    K = len(residuals)

    # Sweep beta from small to 1; ES^1_beta = sum of weights * sorted_residuals
    # For a given beta, using estimator #1 over K secured positions:
    # M(beta) = floor(beta*(K+1)), R = beta*(K+1) - M
    # ES^1 = -(1/(beta*K)) * [sum_{i=1}^{M} r_{i:K} + (beta*K - M) * r_{M+1:K}]
    # We want the smallest beta such that this is <= 0, i.e. the sum <= 0.

    beta_grid = np.linspace(1.0 / K, 1.0 - 1.0 / K, n_grid)

    for beta in beta_grid:
        bK = beta * K
        M = int(np.floor(bK))
        frac = bK - M
        # General estimator #1 formula (paper Table 3 / Section 3):
        # ES^1_beta = -(1/(beta*K)) * [ sum_{i=1}^{M} r_{i:K} + frac * r_{M+1:K} ]
        # Works for M=0 too: sum is empty (0) and frac = bK, giving -residuals[0].
        s = residuals[:M].sum()
        if frac > 0 and M < K:
            s += frac * residuals[M]
        es_val = -s / bK
        if es_val <= 0.0:
            return float(beta)

    return 1.0


# ---------------------------------------------------------------------------
# Compute all nine metrics at once
# ---------------------------------------------------------------------------


def compute_all_metrics(
    estimates: np.ndarray,
    es_true: float,
    x_tilde: np.ndarray,
    alpha: float = ES_ALPHA,
) -> dict[str, float]:
    """Compute all nine benchmark metrics for a given estimator's output.

    Parameters
    ----------
    estimates : array of K capital estimates (positive floats)
    es_true : true ES/VaR value for the model (positive)
    x_tilde : array of K independent out-of-sample P&L realizations
    alpha : confidence level for RB and CT

    Returns
    -------
    Dict with keys 'ME', 'SE', 'DE', 'SB', 'MB', 'RB', 'UP5', 'UP10', 'CT'.
    """
    return {
        "ME": metric_ME(estimates, es_true),
        "SE": metric_SE(estimates, es_true),
        "DE": metric_DE(estimates, es_true),
        "SB": metric_SB(estimates, es_true),
        "MB": metric_MB(estimates, es_true),
        "RB": metric_RB(estimates, es_true, x_tilde, alpha),
        "UP5": metric_UP5(estimates, es_true),
        "UP10": metric_UP10(estimates, es_true),
        "CT": compute_CT(estimates, x_tilde, alpha),
    }
