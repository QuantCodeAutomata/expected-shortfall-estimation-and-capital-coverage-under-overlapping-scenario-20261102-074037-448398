"""
Experiment 1 – Monte Carlo comparison of six ES estimators and a VaR benchmark.

Reproduces the simulation study in Section 4 and Appendix A.1 of the paper:
  "Expected shortfall estimation and capital coverage under overlapping scenarios"

Usage:
  python -m exp.exp1              # reduced K = K_MC_RUN
  python -m exp.exp1 --full       # full  K = K_MC_PAPER (slower)

Outputs (written to results/):
  exp1_metrics_nonoverlap.csv     – all 9 metrics, non-overlapping scheme
  exp1_metrics_overlap.csv        – all 9 metrics, overlapping scheme
  exp1_summary.csv                – combined table
  exp1_fig1_regime_shift.png      – ME/SB across estimators, NOL→OL
  exp1_fig2_fit_bias_safety.png   – Fit-Bias-Safety 2-D trade-off plane
  exp1_fig3_capital_adequacy.png  – CT vs UP5 plane
  exp1_fig4_es_vs_var.png         – ES vs VaR comparison
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ES_ALPHA,
    GARCH_BURNIN,
    K_MC_PAPER,
    K_MC_RUN,
    MC_SEED_BASE,
    N_SAMPLE,
    OVERLAP_WINDOW,
)
from src.distributions import (
    GARCH_CONFIGS,
    STATIC_MODELS,
    true_risk_garch_mc,
)
from src.estimators import ESTIMATOR_NAMES, estimate_batch
from src.metrics import compute_all_metrics
from data.generate_synthetic import generate_garch_batch, generate_static_batch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

# All models: static first, then GARCH
ALL_MODELS_INFO = (
    [("static", m) for m in STATIC_MODELS]
    + [("garch",  c) for c in GARCH_CONFIGS]
)

SCHEMES = ["nonoverlap", "overlap"]


# ---------------------------------------------------------------------------
# True-risk helper
# ---------------------------------------------------------------------------


def _get_true_risk(model_type: str, model: dict, scheme: str) -> tuple[float, float]:
    """Return (ES_true, VaR_true) for the given model and scheme.

    Uses closed-form where available, otherwise large-MC (section 4).
    """
    from src.distributions import (
        true_es_normal_1d, true_var_normal_1d,
        true_es_t_1d, true_var_t_1d,
        true_es_nig, true_var_nig,
        true_es_neg_gpd, true_var_neg_gpd,
        true_es_normal_10d, true_var_normal_10d,
        true_risk_aggregate_mc,
        true_risk_garch_mc,
        sample_neg_gpd, sample_nig,
    )
    is_ov = scheme == "overlap"

    if model_type == "static":
        dist = model["dist"]
        p = model["params"]

        if dist == "normal":
            if is_ov:
                return true_es_normal_10d(), true_var_normal_10d()
            else:
                return true_es_normal_1d(), true_var_normal_1d()

        elif dist == "t":
            nu = p["nu"]
            if is_ov:
                # 10-day sum of standardized t: no closed form → MC
                scale = np.sqrt((nu - 2.0) / nu)
                rng = np.random.default_rng(MC_SEED_BASE + 100)
                sampler = lambda n: rng.standard_t(nu, n) * scale  # noqa: E731
                return true_risk_aggregate_mc(sampler, rng=rng)
            else:
                return true_es_t_1d(nu), true_var_t_1d(nu)

        elif dist == "nig":
            a_nig, b_nig = p["alpha_nig"], p["beta_nig"]
            if is_ov:
                rng = np.random.default_rng(MC_SEED_BASE + 200)
                sampler = lambda n: sample_nig(a_nig, b_nig, n, rng)  # noqa: E731
                return true_risk_aggregate_mc(sampler, rng=rng)
            else:
                return true_es_nig(a_nig, b_nig), true_var_nig(a_nig, b_nig)

        elif dist == "neg_gpd":
            xi = p["xi"]
            if is_ov:
                rng = np.random.default_rng(MC_SEED_BASE + 400)
                sampler = lambda n: sample_neg_gpd(xi, n, rng)  # noqa: E731
                return true_risk_aggregate_mc(sampler, rng=rng)
            else:
                return true_es_neg_gpd(xi), true_var_neg_gpd(xi)
        else:
            raise ValueError(f"Unknown dist {dist}")

    else:  # GARCH – use pre-computed MC from large independent path
        return true_risk_garch_mc(
            omega=model["omega"],
            alpha_g=model["alpha_g"],
            beta_g=model["beta_g"],
            dist=model["dist"],
            nu=model["nu"],
            is_overlapping=(scheme == "overlap"),
            rng=np.random.default_rng(MC_SEED_BASE + 600),
        )


# ---------------------------------------------------------------------------
# Core MC loop
# ---------------------------------------------------------------------------


def run_one_combination(
    model_type: str,
    model: dict,
    scheme: str,
    K: int,
    seed_offset: int,
) -> dict[str, dict[str, float]]:
    """Run the MC for one (model, scheme) pair and return metric dict by estimator.

    Returns
    -------
    metrics_by_est : dict[estimator_name -> dict[metric_name -> float]]
    """
    log.info("  Generating samples (K=%d)...", K)
    t0 = time.time()

    if model_type == "static":
        samples, x_tilde = generate_static_batch(
            model, K, scheme, n=N_SAMPLE, window=OVERLAP_WINDOW,
            seed_offset=seed_offset,
        )
    else:
        samples, x_tilde = generate_garch_batch(
            model, K, scheme, n=N_SAMPLE, window=OVERLAP_WINDOW,
            burnin=GARCH_BURNIN, seed_offset=seed_offset,
        )

    log.info("  Samples ready in %.1fs; sorting...", time.time() - t0)
    sorted_samples = np.sort(samples, axis=1)   # ascending order, shape (K, n)
    log.info("  Sorted in %.1fs; computing true risk...", time.time() - t0)
    es_true, var_true = _get_true_risk(model_type, model, scheme)
    log.info("  ES_true=%.4f  VaR_true=%.4f", es_true, var_true)

    metrics_by_est = {}
    for est_name in ESTIMATOR_NAMES:
        t1 = time.time()
        is_var = est_name == "var"
        true_risk = var_true if is_var else es_true

        # Compute capital estimates for all K sorted samples
        estimates = estimate_batch(sorted_samples, est_name)  # shape (K,)

        # Compute metrics
        m = compute_all_metrics(estimates, true_risk, x_tilde)
        metrics_by_est[est_name] = m
        log.debug("    %s: ME=%.4f SB=%.4f CT=%.4f  (%.1fs)", est_name, m["ME"], m["SB"], m["CT"], time.time() - t1)

    return metrics_by_est


# ---------------------------------------------------------------------------
# Results aggregation
# ---------------------------------------------------------------------------


def run_full_simulation(K: int) -> pd.DataFrame:
    """Run all model × scheme combinations and return combined DataFrame."""
    records = []
    total_combos = len(ALL_MODELS_INFO) * len(SCHEMES)
    done = 0

    for scheme in SCHEMES:
        log.info("======= Scheme: %s =======", scheme)
        for idx, (model_type, model) in enumerate(ALL_MODELS_INFO):
            name = model["name"]
            seed_offset = idx * 10 + (0 if scheme == "nonoverlap" else 1000)
            log.info("[%d/%d] %s | %s", done + 1, total_combos, name, scheme)
            t0 = time.time()

            try:
                metrics = run_one_combination(
                    model_type, model, scheme, K, seed_offset
                )
            except Exception as exc:
                log.error("FAILED %s %s: %s", name, scheme, exc)
                done += 1
                continue

            for est_name, m in metrics.items():
                rec = {
                    "model": name,
                    "model_type": model_type,
                    "scheme": scheme,
                    "estimator": est_name,
                }
                rec.update(m)
                records.append(rec)

            log.info("  Done in %.1fs", time.time() - t0)
            done += 1

    df = pd.DataFrame(records)
    return df


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

METRIC_LABELS = {
    "ME": "ME (Fit)", "SE": "SE (Fit)", "DE": "DE (Fit)",
    "SB": "SB (Bias)", "MB": "MB (Bias)", "RB": "RB (Bias)",
    "UP5": "UP₅ (Safety)", "UP10": "UP₁₀ (Safety)", "CT": "CT (Safety)",
}
EST_COLORS = {
    "es1": "#1f77b4", "es2": "#ff7f0e", "es3": "#2ca02c",
    "es4": "#d62728", "es5": "#9467bd", "es6": "#8c564b",
    "var": "#7f7f7f",
}
EST_LABELS = {
    "es1": "#1", "es2": "#2", "es3": "#3",
    "es4": "#4", "es5": "#5", "es6": "#6",
    "var": "VaR",
}


def _filter(df: pd.DataFrame, scheme: str, model_type: str = "static") -> pd.DataFrame:
    return df[(df["scheme"] == scheme) & (df["model_type"] == model_type)]


def plot_regime_shift(df: pd.DataFrame, out: Path) -> None:
    """Figure 1 analog: ME and SB shift from nonoverlap to overlap per estimator (static models)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, ["ME", "SB"]):
        for est in [e for e in ESTIMATOR_NAMES if e != "var"]:
            nol = _filter(df, "nonoverlap")[df["estimator"] == est][metric].values
            ov = _filter(df, "overlap")[df["estimator"] == est][metric].values
            ax.scatter(nol, ov, label=EST_LABELS[est], color=EST_COLORS[est], alpha=0.7, s=25)
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], "k--", lw=0.8)
        ax.set_xlabel(f"{metric} non-overlapping")
        ax.set_ylabel(f"{metric} overlapping")
        ax.set_title(f"Regime shift: {METRIC_LABELS[metric]}")
        ax.legend(fontsize=7)
    fig.suptitle("Figure 1 – Regime shift from non-overlapping to overlapping sampling (static models)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("Saved %s", out)


def plot_fit_bias_safety(df: pd.DataFrame, out: Path) -> None:
    """Figure 2 analog: Fit (ME) vs Safety (CT) scatter per model-type × scheme."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharey=False, sharex=False)
    combos = [
        ("static", "nonoverlap", axes[0, 0], "Static / Non-overlapping"),
        ("static", "overlap",    axes[0, 1], "Static / Overlapping"),
        ("garch",  "nonoverlap", axes[1, 0], "GARCH / Non-overlapping"),
        ("garch",  "overlap",    axes[1, 1], "GARCH / Overlapping"),
    ]
    for mtype, scheme, ax, title in combos:
        sub = df[(df["model_type"] == mtype) & (df["scheme"] == scheme)]
        for est in ESTIMATOR_NAMES:
            s = sub[sub["estimator"] == est]
            if s.empty:
                continue
            ax.scatter(s["ME"], s["CT"], label=EST_LABELS[est], color=EST_COLORS[est], alpha=0.8, s=30)
        ax.axhline(0.05, color="green", ls="--", lw=0.8, label="CT=5%")
        ax.axhline(0.10, color="orange", ls="--", lw=0.8, label="CT=10%")
        ax.set_xlabel("ME (Fit)")
        ax.set_ylabel("CT (Safety)")
        ax.set_title(title)
        if mtype == "static" and scheme == "nonoverlap":
            ax.legend(fontsize=7)
    fig.suptitle("Figure 2 – Fit vs Safety trade-off")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("Saved %s", out)


def plot_capital_adequacy(df: pd.DataFrame, out: Path) -> None:
    """Figure 3 analog: CT vs UP5 capital adequacy plane."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, scheme in zip(axes, SCHEMES):
        sub = df[df["scheme"] == scheme]
        for est in ESTIMATOR_NAMES:
            s = sub[sub["estimator"] == est]
            if s.empty:
                continue
            ax.scatter(s["UP5"], s["CT"], label=EST_LABELS[est], color=EST_COLORS[est], alpha=0.8, s=30)
        ax.axhline(0.05, color="green", ls="--", lw=0.8)
        ax.axvline(0.05, color="green", ls=":", lw=0.8)
        ax.set_xlabel("UP₅")
        ax.set_ylabel("CT")
        ax.set_title(f"Capital adequacy – {scheme}")
        ax.legend(fontsize=7)
    fig.suptitle("Figure 3 – Capital adequacy plane: CT vs UP₅")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("Saved %s", out)


def plot_es_vs_var(df: pd.DataFrame, out: Path) -> None:
    """Figure 4 analog: ES estimator CT vs VaR CT per scheme."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, scheme in zip(axes, SCHEMES):
        sub = df[df["scheme"] == scheme]
        var_ct = sub[sub["estimator"] == "var"]["CT"].values
        for est in [e for e in ESTIMATOR_NAMES if e != "var"]:
            s = sub[sub["estimator"] == est]
            if s.empty:
                continue
            es_ct = s["CT"].values
            n = min(len(es_ct), len(var_ct))
            ax.scatter(var_ct[:n], es_ct[:n], label=EST_LABELS[est],
                       color=EST_COLORS[est], alpha=0.7, s=25)
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], "k--", lw=0.8)
        ax.set_xlabel("VaR CT")
        ax.set_ylabel("ES CT")
        ax.set_title(f"ES vs VaR – {scheme}")
        ax.legend(fontsize=7)
    fig.suptitle("Figure 4 – ES vs VaR capital adequacy comparison")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("Saved %s", out)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 1 – Monte Carlo ES comparison")
    parser.add_argument("--full", action="store_true", help="Use K=K_MC_PAPER instead of K_MC_RUN")
    args = parser.parse_args()

    K = K_MC_PAPER if args.full else K_MC_RUN
    log.info("Starting exp1 with K=%d (%s)", K, "full" if args.full else "reduced")
    t_start = time.time()

    df = run_full_simulation(K)

    # Save tables
    csv_nol = RESULTS / "exp1_metrics_nonoverlap.csv"
    csv_ov  = RESULTS / "exp1_metrics_overlap.csv"
    csv_all = RESULTS / "exp1_summary.csv"

    df[df["scheme"] == "nonoverlap"].to_csv(csv_nol, index=False)
    df[df["scheme"] == "overlap"].to_csv(csv_ov, index=False)
    df.to_csv(csv_all, index=False)
    log.info("Saved results to %s, %s, %s", csv_nol, csv_ov, csv_all)

    # Plots
    plot_regime_shift(df, RESULTS / "exp1_fig1_regime_shift.png")
    plot_fit_bias_safety(df, RESULTS / "exp1_fig2_fit_bias_safety.png")
    plot_capital_adequacy(df, RESULTS / "exp1_fig3_capital_adequacy.png")
    plot_es_vs_var(df, RESULTS / "exp1_fig4_es_vs_var.png")

    # Print summary statistics
    log.info("=== Summary (median CT by scheme/estimator, static models) ===")
    pivot = (
        df[df["model_type"] == "static"]
        .groupby(["scheme", "estimator"])["CT"]
        .median()
        .unstack("scheme")
    )
    print("\nMedian CT (static models):")
    print(pivot.round(4).to_string())

    log.info("Exp1 completed in %.1f min", (time.time() - t_start) / 60)


if __name__ == "__main__":
    main()
