"""
Experiment 3 – Rolling ES/VaR ratio analysis on market data.

Reproduces Section 5.3 and Figure 9 of the paper:
  "Expected shortfall estimation and capital coverage under overlapping scenarios"

For each risk-factor series and Fama-French portfolio, a 250-obs rolling window
is used to estimate ES_{2.5%} / VaR_{1%} under both non-overlapping 1-day and
overlapping 10-day return schemes.  Summary statistics (mean, 2.5th percentile)
are saved as CSVs and plotted in Figure 9 style.

Usage:
  python -m exp.exp3

Outputs (written to results/):
  exp3_ratio_nonoverlap.csv       – rolling ES/VaR ratio stats, non-overlapping
  exp3_ratio_overlap.csv          – rolling ES/VaR ratio stats, overlapping
  exp3_ratio_risk_factors.png     – Figure 9 style: risk factor series
  exp3_ratio_ff_portfolios.png    – Figure 9 style: FF portfolio boxplots
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
import requests

from src.config import (
    FF_END_DATE,
    FF_EXCLUDED_PORTFOLIO,
    FF_START_DATE,
    RATIO_FLOOR,
    ROLLING_WINDOW,
)
from src.estimators import ESTIMATOR_NAMES, estimate_all_batch
from data.data_loader import (
    construct_overlapping_returns,
    load_ff_portfolios,
    load_risk_factors,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

# ES estimator names (exclude 'var' which is the denominator)
ES_NAMES: list[str] = [e for e in ESTIMATOR_NAMES if e != "var"]
EST_LABELS: dict[str, str] = {
    "es1": "#1", "es2": "#2", "es3": "#3",
    "es4": "#4", "es5": "#5", "es6": "#6",
}


# ---------------------------------------------------------------------------
# Fama-French loader with robust fallback parser
# ---------------------------------------------------------------------------

_FF_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "100_Portfolios_10x10_Daily_CSV.zip"
)


def _load_ff_portfolios_local() -> pd.DataFrame:
    """Robust local parser for the Fama-French 100 portfolios CSV.

    The canonical data_loader._load_ff_portfolios() may fail when the FF ZIP
    file's column-header line (line 18, starting with ',SMALL LoBM,...') is one
    line after the section-header line found by the skiprows heuristic.  This
    fallback locates the true column-header line directly.
    """
    log.info("Downloading Fama-French 100 portfolios (fallback parser)...")
    resp = requests.get(_FF_URL, timeout=60)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        raw = zf.read(csv_name).decode("latin-1")

    lines = raw.splitlines()

    # The column-header line starts with a comma (empty index label) and
    # contains portfolio names such as 'SMALL LoBM' or 'ME1 BM2'.
    header_idx: int | None = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(",") and "BM" in stripped:
            header_idx = i
            break

    if header_idx is None:
        raise ValueError("Cannot locate FF column-header line in downloaded CSV.")

    # Find the end of the first (value-weighted) data section: the next line
    # that is non-empty, does not start with a digit (date), and is not the
    # column-header line itself (i.e. the next section's title).
    section_end: int | None = None
    for i in range(header_idx + 1, len(lines)):
        stripped = lines[i].strip()
        if stripped and not stripped[0].isdigit() and not stripped.startswith(","):
            section_end = i
            break

    content = "\n".join(lines[header_idx:section_end])
    df = pd.read_csv(
        io.StringIO(content),
        header=0,
        index_col=0,
        na_values=[-99.99, -999],
        low_memory=False,
    )

    # Retain only 8-digit YYYYMMDD date rows (ignore any stray non-data lines)
    df.index = df.index.astype(str).str.strip()
    mask = df.index.str.match(r"^\d{8}$")
    df = df.loc[mask].copy()
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.sort_index()
    df = df.apply(pd.to_numeric, errors="coerce") / 100.0
    df = df.dropna(how="all")

    df = df.loc[FF_START_DATE:FF_END_DATE]

    if FF_EXCLUDED_PORTFOLIO in df.columns:
        df = df.drop(columns=[FF_EXCLUDED_PORTFOLIO])
        log.info("Dropped FF portfolio: %s", FF_EXCLUDED_PORTFOLIO)

    log.info(
        "FF portfolios (fallback): %d cols, %d rows, %s–%s",
        df.shape[1], df.shape[0], df.index[0].date(), df.index[-1].date(),
    )
    return df


def _get_ff_data() -> pd.DataFrame:
    """Load FF portfolios, falling back to local parser on any error."""
    try:
        return load_ff_portfolios()
    except Exception as exc:
        log.warning("load_ff_portfolios() failed (%s); using local fallback.", exc)
        return _load_ff_portfolios_local()


# ---------------------------------------------------------------------------
# Core rolling-window computation
# ---------------------------------------------------------------------------


def compute_rolling_ratios(
    returns: np.ndarray,
    n: int = ROLLING_WINDOW,
) -> dict[str, np.ndarray]:
    """Vectorized rolling-window ES_{2.5%} / VaR_{1%} ratio computation.

    For each rolling 250-obs window (t = n .. len(returns)), sorts the window,
    runs estimate_all_batch, and forms the ratio of each ES estimator to VaR.
    Windows where VaR <= 0 are discarded.

    Parameters
    ----------
    returns : 1-D array of return observations
    n : rolling window size (default 250)

    Returns
    -------
    Dict mapping ES estimator name -> 1-D array of valid ratio values.
    """
    T = len(returns)
    if T < n:
        return {e: np.array([], dtype=float) for e in ES_NAMES}

    # Build all sliding windows in one vectorised step: shape (T-n+1, n)
    windows = np.lib.stride_tricks.sliding_window_view(np.ascontiguousarray(returns), n)
    sorted_windows = np.sort(windows, axis=1)  # ascending sort per row

    ests = estimate_all_batch(sorted_windows)  # dict of (T-n+1,) arrays
    var_vals = ests["var"]
    valid = var_vals > 0

    result: dict[str, np.ndarray] = {}
    for e in ES_NAMES:
        es_vals = ests[e]
        result[e] = es_vals[valid] / var_vals[valid]

    return result


def summarize_ratios(ratios: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Compute mean and 2.5th percentile of ratio time-series per estimator.

    Parameters
    ----------
    ratios : output from compute_rolling_ratios

    Returns
    -------
    Dict mapping estimator name -> {'mean_ratio': float, 'q025_ratio': float}.
    """
    out: dict[str, dict[str, float]] = {}
    for e in ES_NAMES:
        r = ratios[e]
        if len(r) == 0:
            out[e] = {"mean_ratio": float("nan"), "q025_ratio": float("nan")}
        else:
            out[e] = {
                "mean_ratio": float(np.mean(r)),
                "q025_ratio": float(np.percentile(r, 2.5)),
            }
    return out


# ---------------------------------------------------------------------------
# Per-scheme processing helpers
# ---------------------------------------------------------------------------


def process_risk_factors_scheme(scheme: str, rf_data: dict) -> list[dict]:
    """Compute rolling ES/VaR ratio stats for all 12 risk-factor series.

    Parameters
    ----------
    scheme : 'nonoverlap' or 'overlap'
    rf_data : output of load_risk_factors()

    Returns
    -------
    List of record dicts with keys: series, estimator, mean_ratio, q025_ratio,
    is_short_rate.
    """
    records: list[dict] = []
    for name, data in rf_data.items():
        rets = data["returns"]
        if scheme == "overlap":
            rets = construct_overlapping_returns(rets, data["return_type"])
        arr = rets.values
        n_windows = max(0, len(arr) - ROLLING_WINDOW + 1)
        log.info("  RF '%s' (%s): %d obs → %d windows", name, scheme, len(arr), n_windows)
        ratios = compute_rolling_ratios(arr)
        summary = summarize_ratios(ratios)
        for e in ES_NAMES:
            records.append({
                "series": name,
                "estimator": e,
                "mean_ratio": summary[e]["mean_ratio"],
                "q025_ratio": summary[e]["q025_ratio"],
                "is_short_rate": data["is_short_rate"],
            })
    return records


def process_ff_scheme(ff: pd.DataFrame, scheme: str) -> list[dict]:
    """Compute rolling ES/VaR ratio stats for all 99 FF portfolio columns.

    Parameters
    ----------
    ff : DataFrame of shape (T, 99) from load_ff_portfolios()
    scheme : 'nonoverlap' or 'overlap'

    Returns
    -------
    List of record dicts with keys: series, estimator, mean_ratio, q025_ratio.
    """
    records: list[dict] = []
    for col in ff.columns:
        rets = ff[col].dropna()
        if scheme == "overlap":
            rets = construct_overlapping_returns(rets, "relative")
        arr = rets.values
        ratios = compute_rolling_ratios(arr)
        summary = summarize_ratios(ratios)
        for e in ES_NAMES:
            records.append({
                "series": col,
                "estimator": e,
                "mean_ratio": summary[e]["mean_ratio"],
                "q025_ratio": summary[e]["q025_ratio"],
            })
    log.info("  FF portfolios (%s): processed %d columns", scheme, len(ff.columns))
    return records


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

_X_POS = list(range(1, 7))
_X_LABELS = [EST_LABELS[e] for e in ES_NAMES]


def _annotate_ax(ax: plt.Axes, ymin: float, ymax: float) -> None:
    """Add green band above RATIO_FLOOR and dashed line at 1.0."""
    ax.axhspan(RATIO_FLOOR, max(ymax * 1.05, 1.5), color="forestgreen", alpha=0.12, zorder=0)
    ax.axhline(1.0, color="gray", ls="--", lw=0.9, zorder=1)


def plot_risk_factors(
    rf_nol: list[dict],
    rf_ov: list[dict],
    out: Path,
) -> None:
    """Figure 9 style: 2-row × 2-col grid of risk-factor ES/VaR ratios.

    Top row: non-overlapping; Bottom row: overlapping.
    Left column: mean ratio; Right column: 2.5th percentile ratio.
    Gray circles = non-short-rate series; gray squares = short-rate series.
    Black diamonds = median across all 12 series.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    for row_idx, (records, scheme_label) in enumerate([
        (rf_nol, "Non-overlapping (1-day)"),
        (rf_ov,  "Overlapping (10-day)"),
    ]):
        df = pd.DataFrame(records)
        series_names = df["series"].unique()

        for col_idx, (stat_key, stat_label) in enumerate([
            ("mean_ratio",  "Mean ES/VaR ratio"),
            ("q025_ratio",  "2.5th pct ES/VaR ratio"),
        ]):
            ax = axes[row_idx, col_idx]

            # Collect y values for ylim computation
            all_vals = df[stat_key].dropna().values
            ymin = float(np.nanmin(all_vals)) if len(all_vals) else 0.5
            ymax = float(np.nanmax(all_vals)) if len(all_vals) else 2.0

            _annotate_ax(ax, ymin, ymax)

            # Individual series markers
            for sname in series_names:
                sdf = df[df["series"] == sname]
                is_sr = bool(sdf["is_short_rate"].iloc[0])
                marker = "s" if is_sr else "o"
                ys = [
                    float(sdf.loc[sdf["estimator"] == e, stat_key].iloc[0])
                    if (sdf["estimator"] == e).any() else float("nan")
                    for e in ES_NAMES
                ]
                ax.scatter(_X_POS, ys, color="gray", marker=marker,
                           s=40, alpha=0.65, zorder=3, linewidths=0)

            # Median across all series (black diamond)
            med_ys = [
                float(df.loc[df["estimator"] == e, stat_key].median())
                for e in ES_NAMES
            ]
            ax.scatter(_X_POS, med_ys, color="black", marker="D",
                       s=70, zorder=5, label="Median")

            ax.set_xticks(_X_POS)
            ax.set_xticklabels(_X_LABELS)
            ax.set_xlim(0.5, 6.5)
            ylim_lo = min(ymin * 0.95, RATIO_FLOOR * 0.92)
            ylim_hi = max(ymax * 1.05, 1.08)
            ax.set_ylim(ylim_lo, ylim_hi)
            ax.set_xlabel("Estimator")
            ax.set_ylabel(stat_label)
            ax.set_title(f"{scheme_label} – {stat_label}")

    # Single legend for the whole figure
    legend_handles = [
        mlines.Line2D([], [], marker="o", color="gray", ls="none", ms=7,
                      label="Non-short-rate"),
        mlines.Line2D([], [], marker="s", color="gray", ls="none", ms=7,
                      label="Short-rate"),
        mlines.Line2D([], [], marker="D", color="black", ls="none", ms=8,
                      label="Median"),
        mlines.Line2D([], [], color="forestgreen", lw=8, alpha=0.3,
                      label=f"Floor ≥ {RATIO_FLOOR}"),
        mlines.Line2D([], [], color="gray", ls="--", lw=1.2, label="Ratio = 1.0"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5,
               fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(
        "Figure 9 – Rolling ES₂.₅% / VaR₁% ratio: risk factor series",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out)


def plot_ff_portfolios(
    ff_nol: list[dict],
    ff_ov: list[dict],
    out: Path,
) -> None:
    """Figure 9 style: boxplot of mean ES/VaR ratios across 99 FF portfolios.

    Two rows: top = non-overlapping, bottom = overlapping.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))

    for row_idx, (records, scheme_label) in enumerate([
        (ff_nol, "Non-overlapping (1-day)"),
        (ff_ov,  "Overlapping (10-day)"),
    ]):
        ax = axes[row_idx]
        df = pd.DataFrame(records)

        all_vals = df["mean_ratio"].dropna().values
        ymin = float(np.nanmin(all_vals)) if len(all_vals) else 0.5
        ymax = float(np.nanmax(all_vals)) if len(all_vals) else 2.0

        _annotate_ax(ax, ymin, ymax)

        box_data = [
            df.loc[df["estimator"] == e, "mean_ratio"].dropna().values
            for e in ES_NAMES
        ]
        ax.boxplot(
            box_data,
            positions=_X_POS,
            widths=0.5,
            patch_artist=True,
            boxprops={"facecolor": "lightgray", "linewidth": 0.8},
            medianprops={"color": "black", "linewidth": 2.0},
            whiskerprops={"linewidth": 0.8},
            capprops={"linewidth": 0.8},
            flierprops={"marker": "o", "markersize": 3, "alpha": 0.5,
                        "markeredgewidth": 0.5},
            zorder=3,
        )

        ax.set_xticks(_X_POS)
        ax.set_xticklabels(_X_LABELS)
        ax.set_xlim(0.5, 6.5)
        ylim_lo = min(ymin * 0.95, RATIO_FLOOR * 0.92)
        ylim_hi = max(ymax * 1.05, 1.08)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_xlabel("Estimator")
        ax.set_ylabel("Mean ES/VaR ratio")
        ax.set_title(f"Fama-French portfolios – {scheme_label}")

    legend_handles = [
        mlines.Line2D([], [], color="forestgreen", lw=8, alpha=0.3,
                      label=f"Floor ≥ {RATIO_FLOOR}"),
        mlines.Line2D([], [], color="gray", ls="--", lw=1.2, label="Ratio = 1.0"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2,
               fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(
        "Figure 9 – Rolling ES₂.₅% / VaR₁% ratio: Fama-French portfolios (99 series)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.time()

    # --- Risk factors ---
    log.info("=== Loading risk factors ===")
    rf_data = load_risk_factors()

    log.info("=== Risk factors: non-overlapping ===")
    rf_nol = process_risk_factors_scheme("nonoverlap", rf_data)

    log.info("=== Risk factors: overlapping ===")
    rf_ov = process_risk_factors_scheme("overlap", rf_data)

    # --- Fama-French portfolios ---
    log.info("=== Loading Fama-French portfolios ===")
    ff = _get_ff_data()

    log.info("=== FF portfolios: non-overlapping ===")
    ff_nol = process_ff_scheme(ff, "nonoverlap")

    log.info("=== FF portfolios: overlapping ===")
    ff_ov = process_ff_scheme(ff, "overlap")

    # --- Save CSVs (strip is_short_rate helper column) ---
    csv_cols = ["series", "estimator", "mean_ratio", "q025_ratio"]

    nol_df = pd.DataFrame(rf_nol + ff_nol)[csv_cols]
    ov_df  = pd.DataFrame(rf_ov  + ff_ov )[csv_cols]

    nol_path = RESULTS / "exp3_ratio_nonoverlap.csv"
    ov_path  = RESULTS / "exp3_ratio_overlap.csv"
    nol_df.to_csv(nol_path, index=False)
    ov_df.to_csv(ov_path, index=False)
    log.info("Saved %s  (%d rows)", nol_path, len(nol_df))
    log.info("Saved %s  (%d rows)", ov_path,  len(ov_df))

    # --- Plots ---
    plot_risk_factors(rf_nol, rf_ov, RESULTS / "exp3_ratio_risk_factors.png")
    plot_ff_portfolios(ff_nol, ff_ov, RESULTS / "exp3_ratio_ff_portfolios.png")

    # --- Sample summary for S&P 500 ---
    sp500_nol = [r for r in rf_nol if r["series"] == "S&P 500"]
    if sp500_nol:
        log.info("=== S&P 500 sample mean ratios (non-overlapping) ===")
        for r in sp500_nol:
            log.info("  %s: mean=%.4f  q025=%.4f",
                     EST_LABELS.get(r["estimator"], r["estimator"]),
                     r["mean_ratio"], r["q025_ratio"])

    log.info("Exp3 completed in %.1f min", (time.time() - t_start) / 60)


if __name__ == "__main__":
    main()
