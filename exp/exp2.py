"""
Experiment 2 – Market-data rolling capital coverage analysis.

Reproduces the empirical study in Section 5, Table 5 of the paper:
  "Expected shortfall estimation and capital coverage under overlapping scenarios"

Usage:
  python -m exp.exp2

Outputs (written to results/):
  exp2_ct_nonoverlap.csv      – columns: series, estimator, CT  (all series)
  exp2_ct_overlap.csv         – columns: series, estimator, CT  (all series)
  exp2_ct_risk_factors.png    – Figure 7 style: CT per estimator, risk factors
  exp2_ct_ff_portfolios.png   – Figure 8 style: boxplot CT for FF portfolios
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    CT_AMBER_MAX,
    CT_GREEN_MAX,
    RATIO_SCALE_VAR,
    ROLLING_WINDOW,
)
from src.estimators import ESTIMATOR_NAMES, WEIGHTS, estimate_batch
from src.metrics import compute_CT
from data.data_loader import (
    construct_overlapping_returns,
    load_ff_portfolios,
    load_risk_factors,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

N = ROLLING_WINDOW  # 250

EST_COLORS: dict[str, str] = {
    "es1": "#1f77b4",
    "es2": "#ff7f0e",
    "es3": "#2ca02c",
    "es4": "#d62728",
    "es5": "#9467bd",
    "es6": "#8c564b",
    "var": "#7f7f7f",
}
EST_LABELS: dict[str, str] = {
    "es1": "#1", "es2": "#2", "es3": "#3",
    "es4": "#4", "es5": "#5", "es6": "#6",
    "var": "VaR",
}


# ---------------------------------------------------------------------------
# Core rolling CT computation
# ---------------------------------------------------------------------------


def compute_rolling_ct(
    series: pd.Series,
    return_type: str,
    scheme: str,
) -> dict[str, float]:
    """Compute CT for each estimator using a rolling 250-observation window.

    Parameters
    ----------
    series      : 1-day return series (losses as negative numbers)
    return_type : 'absolute' | 'relative' — passed to construct_overlapping_returns
    scheme      : 'nonoverlap' uses 1-day series; 'overlap' uses 10-day overlapping series

    Returns
    -------
    Dict mapping each estimator name to its CT value.
    """
    clean = series.dropna()
    if scheme == "nonoverlap":
        vals: np.ndarray = clean.values
    else:
        ov = construct_overlapping_returns(clean, return_type)
        vals = ov.values

    T = len(vals)
    # For the overlap scheme the capital estimate from window [i..i+N-1] must be
    # confronted with the *next non-overlapping* 10-day return, i.e. vals[i+N+9].
    # Using vals[i+N] would pair the estimate with a return that shares 9 of the
    # same underlying daily observations as the training window — artificially
    # deflating CT.  Section 5 of the paper compares ES estimates with "the
    # subsequent realized return in the corresponding scheme", which for the
    # overlapping construction means the forward non-overlapping 10-day sum.
    horizon = 9 if scheme == "overlap" else 0
    min_len = N + horizon + 1
    if T <= min_len:
        log.warning(
            "'%s' [%s]: series too short (%d <= %d), returning NaN",
            series.name, scheme, T, min_len,
        )
        return {est: np.nan for est in ESTIMATOR_NAMES}

    num_obs = T - N - horizon  # number of (estimate, realized) pairs

    # Build sliding window matrix shape (num_obs, N) via stride tricks (no copy)
    # window i  = vals[i : i+N],  realized at step i = vals[i+N+horizon]
    all_windows = np.lib.stride_tricks.sliding_window_view(vals, N)
    train = all_windows[:num_obs]              # shape (num_obs, N)
    realized = vals[N + horizon:]              # shape (num_obs,)

    # Sort each training window ascending (required by estimate_batch)
    sorted_train = np.sort(train, axis=1)  # shape (num_obs, N)

    ct_by_est: dict[str, float] = {}
    for est in ESTIMATOR_NAMES:
        estimates = estimate_batch(sorted_train, est)    # shape (num_obs,)
        ct = compute_CT(estimates, realized)
        ct_by_est[est] = ct

    log.info(
        "'%s' [%s]: n_obs=%d | CT: %s",
        series.name,
        scheme,
        num_obs,
        "  ".join(f"{e}={ct_by_est[e]:.4f}" for e in ESTIMATOR_NAMES),
    )
    return ct_by_est


# ---------------------------------------------------------------------------
# Risk-factor experiment
# ---------------------------------------------------------------------------


def run_risk_factors() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run rolling CT on all 12 risk-factor series for both schemes.

    Returns
    -------
    (df_nonoverlap, df_overlap) — each with columns: series, estimator, CT
    """
    log.info("=== Loading risk factors ===")
    rf = load_risk_factors()

    records_nol: list[dict] = []
    records_ov: list[dict] = []

    for name, info in rf.items():
        returns: pd.Series = info["returns"]
        return_type: str = info["return_type"]
        returns.name = name

        log.info("--- Risk factor: '%s' (return_type=%s) ---", name, return_type)
        for scheme, records in [("nonoverlap", records_nol), ("overlap", records_ov)]:
            ct_map = compute_rolling_ct(returns, return_type, scheme)
            for est, ct in ct_map.items():
                records.append({"series": name, "estimator": est, "CT": ct})

    return pd.DataFrame(records_nol), pd.DataFrame(records_ov)


# ---------------------------------------------------------------------------
# Fama-French portfolio experiment
# ---------------------------------------------------------------------------


def run_ff_portfolios() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run rolling CT on all 99 Fama-French portfolio series for both schemes.

    Returns
    -------
    (df_nonoverlap, df_overlap) — each with columns: series, estimator, CT.
    Both DataFrames are empty if the portfolio data cannot be loaded.
    """
    _empty = pd.DataFrame(columns=["series", "estimator", "CT"])

    log.info("=== Loading Fama-French portfolios ===")
    try:
        ff: pd.DataFrame = load_ff_portfolios()
    except Exception as exc:
        log.error("Failed to load FF portfolios (%s) — skipping FF analysis", exc)
        return _empty.copy(), _empty.copy()

    records_nol: list[dict] = []
    records_ov: list[dict] = []

    for col in ff.columns:
        s: pd.Series = ff[col].dropna()
        s.name = col
        log.info("--- FF portfolio: '%s' ---", col)

        for scheme, records in [("nonoverlap", records_nol), ("overlap", records_ov)]:
            ct_map = compute_rolling_ct(s, "relative", scheme)
            for est, ct in ct_map.items():
                records.append({"series": col, "estimator": est, "CT": ct})

    return pd.DataFrame(records_nol), pd.DataFrame(records_ov)


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------


def _display_ct(est: str, ct: float) -> float:
    """Return the display-scaled CT: VaR CT is multiplied by RATIO_SCALE_VAR (2.5)."""
    return ct * RATIO_SCALE_VAR if est == "var" else ct


def plot_ct_risk_factors(
    df_nol: pd.DataFrame,
    df_ov: pd.DataFrame,
    out: Path,
) -> None:
    """Figure 7 style – grouped bar chart of CT values for 12 risk-factor series.

    One row per scheme (non-overlapping / overlapping).  Each series has 7 bars,
    one per estimator.  VaR CT is multiplied by 2.5 for visual alignment.
    """
    series_names: list[str] = df_nol["series"].unique().tolist()
    n_series = len(series_names)
    n_est = len(ESTIMATOR_NAMES)
    x = np.arange(n_series)
    bar_w = 0.8 / n_est

    fig, axes = plt.subplots(2, 1, figsize=(max(12, n_series * 1.1), 10), sharey=False)
    scheme_info = [
        (df_nol, "Non-overlapping (1-day)"),
        (df_ov,  "Overlapping (10-day)"),
    ]

    for ax, (df, title) in zip(axes, scheme_info):
        for i, est in enumerate(ESTIMATOR_NAMES):
            sub = (
                df[df["estimator"] == est]
                .set_index("series")
                .reindex(series_names)
            )
            ct_vals = np.array([
                _display_ct(est, v) for v in sub["CT"].values
            ])
            offset = (i - n_est / 2.0 + 0.5) * bar_w
            ax.bar(
                x + offset, ct_vals, width=bar_w * 0.9,
                color=EST_COLORS[est], label=EST_LABELS[est], alpha=0.85,
            )

        ax.axhline(CT_GREEN_MAX, color="green",  ls="--", lw=1.2, label=f"CT={CT_GREEN_MAX:.0%}")
        ax.axhline(CT_AMBER_MAX, color="orange", ls="--", lw=1.2, label=f"CT={CT_AMBER_MAX:.0%}")
        ax.set_xticks(x)
        ax.set_xticklabels(series_names, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("CT  (VaR ×2.5 for display)")
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=4, loc="upper right")

    fig.suptitle("Figure 7 – Rolling CT: market risk factors", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("Saved %s", out)


def plot_ct_ff_portfolios(
    df_nol: pd.DataFrame,
    df_ov: pd.DataFrame,
    out: Path,
) -> None:
    """Figure 8 style – boxplot of CT across 99 FF portfolios per estimator.

    Two panels side by side (non-overlapping / overlapping).
    VaR CT is multiplied by 2.5 for visual alignment.
    If both DataFrames are empty (loading failed), saves a blank placeholder.
    """
    if df_nol.empty and df_ov.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "FF portfolio data unavailable", ha="center", va="center",
                transform=ax.transAxes, fontsize=14, color="gray")
        ax.set_axis_off()
        fig.suptitle("Figure 8 – FF portfolio CT (data not loaded)", fontsize=12)
        fig.savefig(out, dpi=120)
        plt.close(fig)
        log.warning("FF portfolio data empty — saved placeholder figure to %s", out)
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    scheme_info = [
        (df_nol, "Non-overlapping (1-day)"),
        (df_ov,  "Overlapping (10-day)"),
    ]

    for ax, (df, title) in zip(axes, scheme_info):
        box_data: list[np.ndarray] = []
        tick_labels: list[str] = []

        for est in ESTIMATOR_NAMES:
            ct_raw = df[df["estimator"] == est]["CT"].dropna().values
            ct_scaled = np.array([_display_ct(est, v) for v in ct_raw])
            box_data.append(ct_scaled)
            tick_labels.append(EST_LABELS[est])

        bp = ax.boxplot(
            box_data,
            tick_labels=tick_labels,
            patch_artist=True,
            notch=False,
            medianprops={"color": "black", "lw": 1.5},
        )
        for patch, est in zip(bp["boxes"], ESTIMATOR_NAMES):
            patch.set_facecolor(EST_COLORS[est])
            patch.set_alpha(0.75)

        ax.axhline(CT_GREEN_MAX, color="green",  ls="--", lw=1.2, label=f"CT={CT_GREEN_MAX:.0%}")
        ax.axhline(CT_AMBER_MAX, color="orange", ls="--", lw=1.2, label=f"CT={CT_AMBER_MAX:.0%}")
        ax.set_ylabel("CT  (VaR ×2.5 for display)")
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle("Figure 8 – Rolling CT: Fama-French 99 portfolios (boxplot)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("Saved %s", out)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.time()
    log.info("Starting exp2 – rolling capital coverage analysis")

    # --- Risk factors ---
    df_rf_nol, df_rf_ov = run_risk_factors()

    # --- Fama-French portfolios ---
    df_ff_nol, df_ff_ov = run_ff_portfolios()

    # --- Save CSVs (risk factors first, then FF portfolios appended) ---
    csv_nol = RESULTS / "exp2_ct_nonoverlap.csv"
    csv_ov  = RESULTS / "exp2_ct_overlap.csv"

    frames_nol = [df for df in [df_rf_nol, df_ff_nol] if not df.empty]
    frames_ov  = [df for df in [df_rf_ov,  df_ff_ov]  if not df.empty]
    pd.concat(frames_nol, ignore_index=True).to_csv(csv_nol, index=False)
    pd.concat(frames_ov,  ignore_index=True).to_csv(csv_ov,  index=False)
    log.info("Saved CT tables: %s, %s", csv_nol, csv_ov)

    # --- Plots ---
    plot_ct_risk_factors(df_rf_nol, df_rf_ov, RESULTS / "exp2_ct_risk_factors.png")
    plot_ct_ff_portfolios(df_ff_nol, df_ff_ov, RESULTS / "exp2_ct_ff_portfolios.png")

    elapsed = (time.time() - t_start) / 60.0
    log.info("exp2 completed in %.1f min", elapsed)

    # --- Print summary for key series ---
    log.info("=== CT summary (non-overlapping) ===")
    for sname in ["S&P 500", "US 10Y Note"]:
        sub = df_rf_nol[df_rf_nol["series"] == sname]
        if not sub.empty:
            vals = "  ".join(f"{r['estimator']}={r['CT']:.4f}" for _, r in sub.iterrows())
            log.info("  %s: %s", sname, vals)

    log.info("=== CT summary (overlapping) ===")
    for sname in ["S&P 500", "US 10Y Note"]:
        sub = df_rf_ov[df_rf_ov["series"] == sname]
        if not sub.empty:
            vals = "  ".join(f"{r['estimator']}={r['CT']:.4f}" for _, r in sub.iterrows())
            log.info("  %s: %s", sname, vals)


if __name__ == "__main__":
    main()
