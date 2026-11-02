"""
Order-statistic ES estimators and VaR benchmark from Table 1 of the paper.

All estimators accept a 1-D array of P&L observations (losses as negative
numbers) and return a positive capital number.  Internally each estimator is
implemented as a dot product of a normalised weight vector with the negated
sorted sample prefix, following the L-estimator representation described in
Section 2.2.

Weight vectors for n=250, ES alpha=2.5% match Table 4 of the paper.
"""

from __future__ import annotations

import numpy as np

from src.config import ES_ALPHA, N_SAMPLE, VAR_ALPHA, XI_ESTIMATOR

# ---------------------------------------------------------------------------
# Weight-vector construction
# ---------------------------------------------------------------------------

def _es_weights_1(n: int, alpha: float) -> np.ndarray:
    """Estimator #1 weights (paper eq. for ES^1).

    w_i = 1/(alpha*n) for i=1..floor(alpha*n),
    w_{floor(alpha*n)+1} = (alpha*n - floor(alpha*n)) / (alpha*n).
    """
    an = alpha * n
    m = int(np.floor(an))
    w = np.zeros(n)
    w[:m] = 1.0 / an
    frac = an - m
    if frac > 0 and m < n:
        w[m] = frac / an
    return w


def _es_weights_2(n: int, alpha: float) -> np.ndarray:
    """Estimator #2 weights (paper eq. for ES^2)."""
    m = int(np.floor(alpha * n))
    w = np.zeros(n)
    if m > 0:
        w[:m] = 1.0 / m
    return w


def _es_weights_3(n: int, alpha: float) -> np.ndarray:
    """Estimator #3 weights (paper eq. for ES^3), unnormalized then normalized.

    Unnormalized: w_1 = 3/(2*M), w_i = 1/M for i=2..M (M = floor(alpha*(n+1))).
    Sum ≈ 1.083 for n=250, alpha=2.5%.  Normalized so sum=1.
    """
    M = int(np.floor(alpha * (n + 1)))
    w = np.zeros(n)
    if M == 0:
        return w
    w[0] = 1.5 / M
    w[1:M] = 1.0 / M
    total = w.sum()
    return w / total


def _es_weights_4(n: int, alpha: float) -> np.ndarray:
    """Estimator #4 weights (paper eq. for ES^4), normalized to sum=1."""
    an1 = alpha * (n + 1)
    M = int(np.floor(an1))
    R = an1 - M
    w = np.zeros(n)
    if M == 0:
        return w
    # w_1 = (3/2) / (alpha*(n+1))
    w[0] = 1.5 / an1
    # w_i = 1/(alpha*(n+1)) for i=2..M-1
    if M >= 2:
        w[1 : M - 1] = 1.0 / an1
    # w_M = (1 + 2R - R^2) / (2 * alpha*(n+1))
    if M - 1 >= 0 and M - 1 < n:
        w[M - 1] = (1.0 + 2 * R - R ** 2) / (2 * an1)
    # w_{M+1} = R^2 / (2 * alpha*(n+1))
    if M < n:
        w[M] = R ** 2 / (2 * an1)
    total = w.sum()
    if total > 0:
        w /= total
    return w


def _es_weights_5(n: int, alpha: float, xi: float) -> np.ndarray:
    """Estimator #5 weights (paper eq. for ES^5), unnormalized then normalized.

    Unnormalized: w_1 = (1/2 + 1/(1-xi))/M, w_i = 1/M for i=2..M.
    Sum ≈ 1.167 for n=250, alpha=2.5%, xi=1/3.
    """
    M = int(np.floor(alpha * (n + 1)))
    w = np.zeros(n)
    if M == 0:
        return w
    w[0] = (0.5 + 1.0 / (1.0 - xi)) / M
    w[1:M] = 1.0 / M
    total = w.sum()
    return w / total


def _es_weights_6(n: int, alpha: float, xi: float) -> np.ndarray:
    """Estimator #6 weights (paper eq. for ES^6), unnormalized then normalized.

    Combines the enhanced first weight from #5 with the interpolated tail of #4.
    Sum ≈ 1.080 for n=250, alpha=2.5%, xi=1/3.
    """
    an1 = alpha * (n + 1)
    M = int(np.floor(an1))
    R = an1 - M
    w = np.zeros(n)
    if M == 0:
        return w
    w[0] = (0.5 + 1.0 / (1.0 - xi)) / an1
    if M >= 2:
        w[1 : M - 1] = 1.0 / an1
    if M - 1 >= 0 and M - 1 < n:
        w[M - 1] = (1.0 + 2 * R - R ** 2) / (2 * an1)
    if M < n:
        w[M] = R ** 2 / (2 * an1)
    total = w.sum()
    if total > 0:
        w /= total
    return w


def _var_weights(n: int, alpha: float) -> np.ndarray:
    """VaR benchmark weights (paper eq. for VaR benchmark).

    hat_VaR = -[(1-R)*x_{M:n} + R*x_{(M+1):n}]
    where M = floor(alpha*(n+1)), R = alpha*(n+1) - M.
    """
    an1 = alpha * (n + 1)
    M = int(np.floor(an1))
    R = an1 - M
    w = np.zeros(n)
    if M - 1 >= 0 and M - 1 < n:
        w[M - 1] = 1.0 - R
    if M < n:
        w[M] = R
    return w


# ---------------------------------------------------------------------------
# Precomputed weight vectors for n=250 (paper calibration)
# ---------------------------------------------------------------------------

WEIGHTS: dict[str, np.ndarray] = {
    "es1": _es_weights_1(N_SAMPLE, ES_ALPHA),
    "es2": _es_weights_2(N_SAMPLE, ES_ALPHA),
    "es3": _es_weights_3(N_SAMPLE, ES_ALPHA),
    "es4": _es_weights_4(N_SAMPLE, ES_ALPHA),
    "es5": _es_weights_5(N_SAMPLE, ES_ALPHA, XI_ESTIMATOR),
    "es6": _es_weights_6(N_SAMPLE, ES_ALPHA, XI_ESTIMATOR),
    "var": _var_weights(N_SAMPLE, VAR_ALPHA),
}

ESTIMATOR_NAMES = ["es1", "es2", "es3", "es4", "es5", "es6", "var"]


# ---------------------------------------------------------------------------
# Single-sample scalar estimators (used in tests and for custom n)
# ---------------------------------------------------------------------------

def estimate_es(
    sample: np.ndarray,
    estimator: str,
    alpha: float = ES_ALPHA,
    xi: float = XI_ESTIMATOR,
) -> float:
    """Compute a single ES or VaR estimate from an unsorted 1-D sample.

    Parameters
    ----------
    sample : array of shape (n,) — P&L observations (losses negative)
    estimator : one of 'es1'..'es6', 'var'
    alpha : confidence level; for estimator 'var', VAR_ALPHA (1%) is always
        used regardless of this argument, consistent with WEIGHTS precomputation.
    xi : shape parameter for estimators #5 and #6

    Returns
    -------
    Positive capital estimate.
    """
    n = len(sample)
    xs = np.sort(sample)  # ascending order

    if estimator == "es1":
        w = _es_weights_1(n, alpha)
    elif estimator == "es2":
        w = _es_weights_2(n, alpha)
    elif estimator == "es3":
        w = _es_weights_3(n, alpha)
    elif estimator == "es4":
        w = _es_weights_4(n, alpha)
    elif estimator == "es5":
        w = _es_weights_5(n, alpha, xi)
    elif estimator == "es6":
        w = _es_weights_6(n, alpha, xi)
    elif estimator == "var":
        w = _var_weights(n, VAR_ALPHA)  # VaR always uses 1%, paper Table 1
    else:
        raise ValueError(f"Unknown estimator '{estimator}'")

    return float(-np.dot(w, xs))


# ---------------------------------------------------------------------------
# Batched estimation: shape (K, n) samples → shape (K,) estimates
# ---------------------------------------------------------------------------

def estimate_batch(
    sorted_samples: np.ndarray,
    estimator: str,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate ES or VaR for a batch of pre-sorted samples.

    Parameters
    ----------
    sorted_samples : array of shape (K, n), each row ascending-sorted
    estimator : estimator key from ESTIMATOR_NAMES
    weights : precomputed weight vector of shape (n,); if None, uses WEIGHTS

    Returns
    -------
    Array of shape (K,) with positive capital estimates.
    """
    if weights is None:
        w = WEIGHTS[estimator]
    else:
        w = weights
    # Capital = -dot(w, sorted_row) = dot(w, -sorted_row)
    return -sorted_samples @ w  # shape (K,)


def estimate_all_batch(sorted_samples: np.ndarray) -> dict[str, np.ndarray]:
    """Compute all seven estimators for a batch of sorted samples.

    Parameters
    ----------
    sorted_samples : array of shape (K, n), rows ascending-sorted

    Returns
    -------
    Dict mapping estimator name to array of shape (K,).
    """
    return {name: estimate_batch(sorted_samples, name) for name in ESTIMATOR_NAMES}


# ---------------------------------------------------------------------------
# Empirical ES (plug-in estimator #1) used in metric computations
# ---------------------------------------------------------------------------

def empirical_es1(
    values: np.ndarray,
    beta: float,
) -> float:
    """Empirical ES at level beta using estimator #1 on values array.

    Used for computing RB and CT metrics.

    Parameters
    ----------
    values : unsorted 1-D array
    beta : confidence level

    Returns
    -------
    ES estimate (positive capital number).
    """
    n = len(values)
    if n == 0:
        return np.nan
    xs = np.sort(values)
    w = _es_weights_1(n, beta)
    return float(-np.dot(w, xs))
