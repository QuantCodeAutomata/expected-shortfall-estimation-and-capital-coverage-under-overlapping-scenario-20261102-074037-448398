"""
Synthetic P&L distribution generators for the Monte Carlo simulation.

Covers static (iid) and dynamic (GARCH) models from Section 4 of the paper.
All generated samples represent P&L (losses are negative numbers) standardized
to zero mean and unit variance unless otherwise noted for GARCH.

True risk targets ES_{2.5%} and VaR_{1%} are computed either in closed form
or via a large independent Monte Carlo where a closed form is unavailable.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.stats import norm, t as student_t, norminvgauss, genpareto

from src.config import (
    ES_ALPHA,
    GARCH1_ALPHA,
    GARCH1_BETA,
    GARCH1_OMEGA,
    GARCH2_ALPHA,
    GARCH2_BETA,
    GARCH2_OMEGA,
    GARCH_BURNIN,
    GPD_XI_VALUES,
    MC_SEED_BASE,
    NIG_PARAMS,
    OVERLAP_WINDOW,
    STUDENT_NU,
    VAR_ALPHA,
)

# Large MC size used to estimate true risk where no closed form exists
_TRUE_RISK_MC = 2_000_000

# ---------------------------------------------------------------------------
# True ES and VaR (analytical or large-MC)
# ---------------------------------------------------------------------------


def _es_from_quantile_func(
    ppf: callable,
    alpha: float,
    n_mc: int = _TRUE_RISK_MC,
    rng: np.random.Generator | None = None,
) -> float:
    """Estimate ES_{alpha} from a quantile function via large-sample MC."""
    if rng is None:
        rng = np.random.default_rng(MC_SEED_BASE + 1)
    u = rng.uniform(0, alpha, size=n_mc)
    return float(-np.mean(ppf(u)))


def true_es_normal_1d(alpha: float = ES_ALPHA) -> float:
    """True ES for standard N(0,1); closed form: phi(Phi^{-1}(alpha))/alpha."""
    # ES = -E[X|X<=q] = phi(q)/alpha for X~N(0,1), q=Phi^{-1}(alpha)
    q = norm.ppf(alpha)
    return float(norm.pdf(q) / alpha)  # positive


def true_var_normal_1d(alpha: float = VAR_ALPHA) -> float:
    """True VaR for standard N(0,1): -Phi^{-1}(alpha)."""
    return float(-norm.ppf(alpha))


def true_es_t_1d(nu: float, alpha: float = ES_ALPHA) -> float:
    """True ES for standardized t(nu); closed form.

    For X ~ t_nu, ES_{alpha}(X) = f(q)*(nu+q^2)/((nu-1)*alpha)
    where q = t_nu^{-1}(alpha) and f is the t_nu PDF.
    Multiply by scale = sqrt((nu-2)/nu) for unit-variance standardization.
    """
    scale = np.sqrt((nu - 2.0) / nu)
    q = student_t.ppf(alpha, df=nu)
    pdf_q = student_t.pdf(q, df=nu)
    # integral_{-inf}^{q} x f(x) dx = -f(q)*(nu+q^2)/(nu-1) for t_nu
    # ES = -E[X|X<=q] = f(q)*(nu+q^2)/((nu-1)*alpha) > 0
    es_unstd = pdf_q * (nu + q ** 2) / ((nu - 1.0) * alpha)
    return float(es_unstd * scale)


def true_var_t_1d(nu: float, alpha: float = VAR_ALPHA) -> float:
    """True VaR for standardized t(nu): -scale * t_{nu}^{-1}(alpha)."""
    scale = np.sqrt((nu - 2) / nu)
    return float(-student_t.ppf(alpha, df=nu) * scale)


# ---------------------------------------------------------------------------
# NIG helper
# ---------------------------------------------------------------------------


def _nig_scipy_params(alpha_nig: float, beta_nig: float) -> dict:
    """Convert paper NIG(alpha, beta) to scipy.stats.norminvgauss params.

    Paper parameterization: NIG(alpha, beta, delta, mu) with
        delta = (alpha^2 - beta^2)^{3/2} / alpha^2
        mu = -delta * beta / sqrt(alpha^2 - beta^2)
    Standardized so mean=0, variance=1.

    scipy: norminvgauss(a, b, loc, scale) where a=alpha*delta, b=beta*delta,
    loc=mu, scale=delta (scipy docs, norminvgauss section).
    """
    gamma = np.sqrt(alpha_nig ** 2 - beta_nig ** 2)
    delta = gamma ** 3 / alpha_nig ** 2
    mu = -delta * beta_nig / gamma
    a = alpha_nig * delta
    b = beta_nig * delta
    return {"a": a, "b": b, "loc": mu, "scale": delta}


def sample_nig(
    alpha_nig: float,
    beta_nig: float,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw from standardized NIG(alpha_nig, beta_nig)."""
    p = _nig_scipy_params(alpha_nig, beta_nig)
    dist = norminvgauss(p["a"], p["b"], loc=p["loc"], scale=p["scale"])
    return dist.rvs(size=size, random_state=rng)


def true_es_nig(alpha_nig: float, beta_nig: float, alpha: float = ES_ALPHA) -> float:
    """True ES for standardized NIG via large-sample MC."""
    rng = np.random.default_rng(MC_SEED_BASE + 100)
    samples = sample_nig(alpha_nig, beta_nig, _TRUE_RISK_MC, rng)
    q = np.quantile(samples, alpha)
    tail = samples[samples <= q]
    return float(-np.mean(tail)) if len(tail) > 0 else float(-q)


def true_var_nig(alpha_nig: float, beta_nig: float, alpha: float = VAR_ALPHA) -> float:
    """True VaR for standardized NIG."""
    p = _nig_scipy_params(alpha_nig, beta_nig)
    dist = norminvgauss(p["a"], p["b"], loc=p["loc"], scale=p["scale"])
    return float(-dist.ppf(alpha))


# ---------------------------------------------------------------------------
# GPD helper
# ---------------------------------------------------------------------------


def _gpd_standardize_params(xi: float) -> tuple[float, float]:
    """Return (mean, std) of standard GPD(xi, loc=0, scale=1).

    mean = 1/(1-xi) for xi < 1
    var  = 1/((1-xi)^2*(1-2*xi)) for xi < 0.5
    """
    mean = 1.0 / (1.0 - xi)
    var = 1.0 / ((1.0 - xi) ** 2 * (1.0 - 2.0 * xi))
    return mean, np.sqrt(var)


def sample_neg_gpd(xi: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw from the *negative* standardized GPD(xi).

    Losses in the left tail: X = -(Y - mean_Y) / std_Y
    where Y ~ GPD(xi, loc=0, scale=1).  Produces mean=0, variance=1
    with heavy left tail.
    """
    mean_y, std_y = _gpd_standardize_params(xi)
    Y = genpareto.rvs(xi, loc=0, scale=1, size=size, random_state=rng)
    return -(Y - mean_y) / std_y


def true_es_neg_gpd(xi: float, alpha: float = ES_ALPHA) -> float:
    """True ES for negative standardized GPD via large-sample MC."""
    rng = np.random.default_rng(MC_SEED_BASE + 200)
    samples = sample_neg_gpd(xi, _TRUE_RISK_MC, rng)
    q = np.quantile(samples, alpha)
    tail = samples[samples <= q]
    return float(-np.mean(tail)) if len(tail) > 0 else float(-q)


def true_var_neg_gpd(xi: float, alpha: float = VAR_ALPHA) -> float:
    """True VaR for negative standardized GPD via large-sample MC."""
    rng = np.random.default_rng(MC_SEED_BASE + 201)
    samples = sample_neg_gpd(xi, _TRUE_RISK_MC, rng)
    return float(-np.quantile(samples, alpha))


# ---------------------------------------------------------------------------
# GARCH simulation
# ---------------------------------------------------------------------------


def _simulate_garch_path(
    omega: float,
    alpha_g: float,
    beta_g: float,
    innovations: np.ndarray,
) -> np.ndarray:
    """Simulate one GARCH(1,1) path Z_t = sigma_t * eps_t.

    Parameters
    ----------
    omega, alpha_g, beta_g : GARCH parameters
    innovations : standardized i.i.d. innovations array of length T

    Returns
    -------
    Z array of shape (T,)
    """
    T = len(innovations)
    sigma2_uncond = omega / (1.0 - alpha_g - beta_g)
    Z = np.empty(T)
    sigma2 = sigma2_uncond
    for t in range(T):
        Z[t] = np.sqrt(sigma2) * innovations[t]
        sigma2 = omega + alpha_g * Z[t] ** 2 + beta_g * sigma2
    return Z


def simulate_garch_batch(
    omega: float,
    alpha_g: float,
    beta_g: float,
    dist: str,
    nu: float,
    n_obs: int,
    K: int,
    burnin: int = GARCH_BURNIN,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Generate K independent GARCH paths (after burn-in) of length n_obs.

    Parameters
    ----------
    omega, alpha_g, beta_g : GARCH parameters
    dist : 'normal' or 't'
    nu : degrees of freedom (used only when dist='t')
    n_obs : number of observations to return per path (e.g. 250+9 for overlap)
    K : number of independent paths
    burnin : warm-up length discarded per path
    rng : numpy Generator (mutually exclusive with seed)
    seed : integer seed (used only when rng is None)

    Returns
    -------
    Array of shape (K, n_obs)
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    total = burnin + n_obs
    result = np.empty((K, n_obs))

    for k in range(K):
        if dist == "normal":
            eps = rng.standard_normal(total)
        else:  # standardized t
            scale = np.sqrt((nu - 2.0) / nu)
            eps = rng.standard_t(nu, size=total) * scale

        Z = _simulate_garch_path(omega, alpha_g, beta_g, eps)
        result[k] = Z[burnin:]

    return result


# ---------------------------------------------------------------------------
# 10-day overlapping sample construction
# ---------------------------------------------------------------------------


def make_overlapping_samples(
    daily_paths: np.ndarray,
    n_out: int = 250,
    window: int = OVERLAP_WINDOW,
) -> np.ndarray:
    """Construct overlapping window sums from daily paths.

    For each k-th path of length n_out + window - 1, form
    X_i = sum_{j=0}^{window-1} Z_{i-j}, i = 0 .. n_out-1.

    Parameters
    ----------
    daily_paths : shape (K, n_out + window - 1)
    n_out : number of overlapping observations
    window : rolling sum width (10-day)

    Returns
    -------
    Array of shape (K, n_out)
    """
    K, L = daily_paths.shape
    assert L >= n_out + window - 1, "daily_paths too short for overlapping sums"
    result = np.empty((K, n_out))
    for j in range(n_out):
        result[:, j] = daily_paths[:, j : j + window].sum(axis=1)
    return result


# ---------------------------------------------------------------------------
# True risk for overlapping / aggregate distributions
# ---------------------------------------------------------------------------


def true_es_normal_10d(alpha: float = ES_ALPHA) -> float:
    """True ES for 10-day sum of iid N(0,1): aggregate ~ N(0, 10)."""
    scale = np.sqrt(OVERLAP_WINDOW)
    q = norm.ppf(alpha)
    return float(scale * norm.pdf(q) / alpha)


def true_var_normal_10d(alpha: float = VAR_ALPHA) -> float:
    """True VaR for 10-day sum of iid N(0,1)."""
    scale = np.sqrt(OVERLAP_WINDOW)
    return float(-scale * norm.ppf(alpha))


def true_risk_aggregate_mc(
    sampler: callable,
    window: int = OVERLAP_WINDOW,
    es_alpha: float = ES_ALPHA,
    var_alpha: float = VAR_ALPHA,
    n_mc: int = _TRUE_RISK_MC,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Estimate true ES and VaR for the 10-day aggregate law via large-sample MC.

    Parameters
    ----------
    sampler : callable(n) → array of n iid 1-day draws
    window : aggregation window
    es_alpha, var_alpha : confidence levels

    Returns
    -------
    (es_true, var_true)
    """
    if rng is None:
        rng = np.random.default_rng(MC_SEED_BASE + 999)
    # Draw n_mc * window daily observations; form n_mc sums
    daily = sampler(n_mc * window)
    agg = daily.reshape(n_mc, window).sum(axis=1)
    es_true = float(-np.mean(agg[agg <= np.quantile(agg, es_alpha)]))
    var_true = float(-np.quantile(agg, var_alpha))
    return es_true, var_true


def true_risk_garch_mc(
    omega: float,
    alpha_g: float,
    beta_g: float,
    dist: str,
    nu: float,
    is_overlapping: bool = False,
    window: int = OVERLAP_WINDOW,
    es_alpha: float = ES_ALPHA,
    var_alpha: float = VAR_ALPHA,
    n_mc: int = 500_000,
    burnin: int = GARCH_BURNIN,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Estimate true ES/VaR for a GARCH model from a large independent MC.

    Draws a single long path and takes non-overlapping windows (stationary
    marginal distribution).

    Returns
    -------
    (es_true, var_true)
    """
    if rng is None:
        rng = np.random.default_rng(MC_SEED_BASE + 777)
    n_path = burnin + n_mc
    total = burnin + n_mc

    if dist == "normal":
        eps = rng.standard_normal(total)
    else:
        scale = np.sqrt((nu - 2.0) / nu)
        eps = rng.standard_t(nu, size=total) * scale

    Z = _simulate_garch_path(omega, alpha_g, beta_g, eps)
    Z = Z[burnin:]  # stationary draws

    if is_overlapping:
        # Non-overlapping 10-day sums
        n_blocks = len(Z) // window
        blocks = Z[: n_blocks * window].reshape(n_blocks, window).sum(axis=1)
        series = blocks
    else:
        series = Z

    q_es = np.quantile(series, es_alpha)
    tail = series[series <= q_es]
    es_true = float(-np.mean(tail)) if len(tail) > 0 else float(-q_es)
    var_true = float(-np.quantile(series, var_alpha))
    return es_true, var_true


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

# Each entry: (model_name, distribution_class, true_risk_fn_for_1d, true_risk_fn_for_10d)
# Actual model specs used in exp1

STATIC_MODELS: list[dict] = [
    {"name": "Normal", "dist": "normal", "params": {}},
    {"name": f"Student-t(nu={STUDENT_NU})", "dist": "t", "params": {"nu": STUDENT_NU}},
]
for _a, _b in NIG_PARAMS:
    STATIC_MODELS.append(
        {"name": f"NIG(a={_a},b={_b})", "dist": "nig", "params": {"alpha_nig": _a, "beta_nig": _b}}
    )
for _xi in GPD_XI_VALUES:
    STATIC_MODELS.append(
        {"name": f"neg-GPD(xi={_xi:.4g})", "dist": "neg_gpd", "params": {"xi": _xi}}
    )

GARCH_CONFIGS = [
    {"name": "GARCH-norm-1", "omega": GARCH1_OMEGA, "alpha_g": GARCH1_ALPHA, "beta_g": GARCH1_BETA, "dist": "normal", "nu": 0},
    {"name": "GARCH-norm-2", "omega": GARCH2_OMEGA, "alpha_g": GARCH2_ALPHA, "beta_g": GARCH2_BETA, "dist": "normal", "nu": 0},
    {"name": "GARCH-t-1",    "omega": GARCH1_OMEGA, "alpha_g": GARCH1_ALPHA, "beta_g": GARCH1_BETA, "dist": "t",      "nu": STUDENT_NU},
    {"name": "GARCH-t-2",    "omega": GARCH2_OMEGA, "alpha_g": GARCH2_ALPHA, "beta_g": GARCH2_BETA, "dist": "t",      "nu": STUDENT_NU},
]
