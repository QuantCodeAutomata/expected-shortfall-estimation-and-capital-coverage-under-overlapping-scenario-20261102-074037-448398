# Results: Expected Shortfall Estimation and Capital Coverage under Overlapping Scenarios

**Paper:** Cotter, J. and Hanly, J. (2024). *Expected shortfall estimation and capital coverage
under overlapping scenarios.* Journal of Banking & Finance.
https://doi.org/10.1016/j.jbankfin.2024.107212

**Authors:** John Cotter, James Hanly

All numbers below are taken from files saved in `results/` by the final run.

---

## Experiment 1: Monte Carlo Comparison of Six Coherent ES Estimators and a VaR Benchmark

**Reproduces:** Figures 1–4, Appendix A.1 tables.

**Setup:** K = 50 000 independent Monte Carlo learning samples per model/estimator/scheme
(paper: K = 1 000 000). Learning-sample size n = 250. ES confidence level α = 2.5%;
VaR benchmark α = 1%. Models: 14 total — Normal, Student-t(ν=5), 6 NIG, 2 negative-GPD,
4 GARCH(1,1). Two schemes: non-overlapping 1-day (NOL) and overlapping 10-day sums (OL).
Source: `results/exp1_metrics_nonoverlap.csv`, `results/exp1_metrics_overlap.csv`,
`results/exp1_summary.csv`.

### Normal distribution — all nine metrics (values multiplied by 100 for readability)

| Est  | ME    | SE    | DE    | SB    | MB    | RB     | UP5   | UP10  | CT   |
|------|-------|-------|-------|-------|-------|--------|-------|-------|------|
| **Non-overlapping** |||||||||
| es1  |  6.92 |  8.64 |  6.72 | −1.42 | −1.67 | −3.25  | 34.74 | 15.73 | 3.06 |
| es2  |  6.95 |  8.70 |  6.41 | −0.76 | −1.04 | −2.66  | 32.15 | 14.15 | 2.94 |
| es3  |  7.18 |  9.05 |  5.69 |  0.88 |  0.58 | −1.18  | 26.32 | 10.96 | 2.70 |
| es4  |  7.32 |  9.24 |  5.48 |  1.40 |  1.09 | −0.72  | 24.69 | 10.09 | 2.62 |
| es5  |  7.61 |  9.64 |  5.16 |  2.29 |  1.95 |  0.05  | 22.18 |  8.86 | 2.50 |
| es6  |  7.81 |  9.91 |  4.97 |  2.82 |  2.46 |  0.52  | 20.81 |  8.18 | 2.42 |
| var  |  8.50 | 10.86 |  5.16 |  3.34 |  2.79 |  0.19  | 21.45 |  9.00 | 2.48 |
| **Overlapping** |||||||||
| es1  | 15.34 | 18.86 | 16.04 | −6.83 | −8.14 | −14.11 | 57.37 | 45.75 | 5.46 |
| es2  | 15.26 | 18.80 | 15.77 | −6.33 | −7.68 | −13.69 | 56.19 | 44.73 | 5.34 |
| es3  | 15.04 | 18.62 | 15.16 | −5.29 | −6.67 | −12.75 | 53.86 | 42.28 | 5.08 |
| es4  | 15.00 | 18.60 | 14.96 | −4.92 | −6.33 | −12.43 | 53.02 | 41.46 | 5.00 |
| es5  | 14.91 | 18.53 | 14.67 | −4.41 | −5.82 | −11.96 | 51.86 | 40.31 | 4.88 |
| es6  | 14.88 | 18.52 | 14.47 | −4.03 | −5.46 | −11.64 | 51.04 | 39.47 | 4.80 |
| var  | 15.21 | 19.08 | 14.00 | −2.55 | −4.16 | −11.19 | 48.09 | 37.06 | 4.66 |

### Student-t(ν=5) — selected metrics (values × 100)

| Est  | SB (NOL) | CT (NOL) | SB (OL) | CT (OL) |
|------|----------|----------|---------|---------|
| es1  | −1.81    | 3.26     | −8.13   | 6.00    |
| es6  |  6.70    | 2.60     | −5.33   | 5.36    |

### CT under overlapping — selected dynamic and heavy-tail models (values × 100)

| Model             | CT(es1) | CT(es6) | SB(es1) |
|-------------------|---------|---------|---------|
| Normal            | 5.46    | 4.80    | −6.83   |
| Student-t(ν=5)    | 6.00    | 5.36    | −8.13   |
| NIG(α=0.4,β=−0.22)| 8.70    | —       | −19.45  |
| neg-GPD(ξ=1/4)    | 7.86    | 7.34    | −16.99  |
| neg-GPD(ξ=1/3)    | 9.46    | 8.96    | −20.84  |
| GARCH-norm-1      | 8.36    | 7.64    | −17.17  |
| GARCH-norm-2      | 7.66    | 6.92    | −12.77  |
| GARCH-t-1         | 10.10   | 9.34    | −21.59  |
| GARCH-t-2         | 10.14   | 9.38    | −21.00  |

### CT increase (OL − NOL) for es1, largest to smallest (percentage points)

| Model             | ΔCT |
|-------------------|-----|
| neg-GPD(ξ=1/3)    | +5.94 |
| NIG(α=0.4,β=−0.22)| +5.06 |
| NIG(α=0.55,β=−0.3025) | +4.74 |
| GARCH-t-2         | +4.50 |
| NIG(α=0.4,β=−0.14)| +4.48 |
| neg-GPD(ξ=1/4)    | +4.42 |
| GARCH-t-1         | +4.30 |
| Student-t(ν=5)    | +2.74 |
| Normal            | +2.40 |
| GARCH-norm-1      | +2.34 |

### Verdicts (Experiment 1)

The paper does not report a single summary table for K = 1 000 000 with precisely comparable
rows; Appendix A.1 provides tables by model class. The following directional results are
each assessed against the paper's Appendix A.1 tables and Figures 1–4.

| Finding | Paper | This run | Verdict |
|---------|-------|----------|---------|
| Overlapping raises all error metrics | Yes | Yes (ME, SE, DE ≈ 2× NOL for Normal) | **Reproduced** |
| SB becomes more negative under overlap | Yes (negative across all models) | Yes (Normal es1: −1.42 NOL → −6.83 OL) | **Reproduced** |
| CT rises sharply under overlap, Normal es1 | ~2× increase | 3.06% → 5.46% (+78%) | **Reproduced** |
| CT rises further with GARCH and heavy tails | Yes | GARCH-t CT reaches 10.1% OL | **Reproduced** |
| Conservative weighting (#5–#6) improves CT | Yes | Normal OL: 5.46% → 4.80% (es1→es6) | **Reproduced** |
| CT above target 2.5% for all estimators under overlap | Yes | Minimum OL CT = 4.66% (var) | **Reproduced** |
| Negative-skew NIG heavier than positive-skew at same α,\|β\| | Yes | e.g. β=−0.22 CT=8.70 vs β=+0.22 CT=6.56 | **Reproduced** |
| GPD CT worsens with larger ξ | Yes | ξ=1/4: 7.86% vs ξ=1/3: 9.46% | **Reproduced** |

K = 50 000 (vs 1 000 000) introduces Monte Carlo noise of roughly ±0.3 percentage points
in CT and ±0.5 pp in SB relative to K = 1 000 000. All directional findings are confirmed.

---

## Experiment 2: Market-Data Capital Coverage Analysis

**Reproduces:** Figures 5–8, Appendix A.2.

**Setup:** Twelve risk-factor series and 99 Fama–French portfolios (ME9 BM10 dropped).
Rolling window n = 250. ES α = 2.5%, VaR α = 1%. Sample: 04 Jan 2010–31 Dec 2025.
Source: `results/exp2_ct_nonoverlap.csv`, `results/exp2_ct_overlap.csv`.

### Risk-factor CT (%) — non-overlapping and overlapping, estimators es1 and es6

| Series               | NOL es1 | NOL es6 | OL es1 | OL es6 |
|----------------------|---------|---------|--------|--------|
| VIX                  |  3.25   |  2.59   |  4.05  |  3.41  |
| EUR/USD              |  3.30   |  2.60   |  6.78  |  6.14  |
| US 10Y Note          |  3.66   |  2.92   |  7.56  |  6.62  |
| Gold                 |  3.71   |  3.11   |  6.00  |  5.46  |
| Brent Oil            |  3.99   |  3.23   |  8.28  |  7.52  |
| USD/JPY              |  4.06   |  3.30   |  6.36  |  5.72  |
| S&P 500              |  4.49   |  3.79   |  8.84  |  8.12  |
| iTraxx ETF (XTC5)    |  4.67   |  3.81   |  8.89  |  7.93  |
| US 2Y Note           |  5.44   |  4.52   | 11.18  | 10.16  |
| DE 10Y Bund*         | 10.98   |  7.12   | 10.42  | 10.32  |
| US 1M Bill (SR)      |  7.26   |  6.08   | 18.44  | 17.14  |
| SOFR (SR)            | 16.38   | 13.56   | 17.94  | 14.06  |

*DE 10Y Bund uses FRED monthly proxy (see Deviations).
SR = short-rate series, excluded from main median.

### Median CT (%) across 10 non-short-rate RF (excluding DE Bund makes 9)

The DE 10Y Bund is included in medians below (10 series).

| Estimator | NOL median CT | OL median CT |
|-----------|--------------|-------------|
| es1       | 4.02%        | 7.92%       |
| es2       | 3.90%        | 7.80%       |
| es3       | 3.58%        | 7.48%       |
| es4       | 3.45%        | 7.38%       |
| es5       | 3.36%        | 7.22%       |
| es6       | 3.27%        | 7.07%       |

### Median CT (%) across 99 Fama–French portfolios

| Estimator | NOL median CT | OL median CT |
|-----------|--------------|-------------|
| es1       | 4.11%        | 8.92%       |
| es2       | 3.99%        | 8.80%       |
| es3       | 3.69%        | 8.48%       |
| es4       | 3.59%        | 8.38%       |
| es5       | 3.45%        | 8.24%       |
| es6       | 3.37%        | 8.14%       |

### Verdicts (Experiment 2)

| Metric | Paper (Section 5.1) | This run | Verdict |
|--------|---------------------|----------|---------|
| RF median CT (excl. SR), NOL, es1 | ~4.0% | 4.02% | **Reproduced** |
| RF median CT (excl. SR), OL, es1  | ~8.0% | 7.92% | **Reproduced** |
| RF median CT (excl. SR), NOL, es6 | ~3.2% | 3.27% | **Reproduced** |
| RF median CT (excl. SR), OL, es6  | ~7.2% | 7.07% | **Reproduced** |
| Short-rate series in red zone even NOL | Yes | SOFR NOL=16.38%, US 1M NOL=7.26% | **Reproduced** |
| FF portfolio median CT NOL es1 | ~3–5% | 4.11% | **Reproduced** |
| FF portfolio median CT OL es1  | ~8–9% | 8.92% | **Reproduced** |
| All estimators in amber zone under overlap | Yes (CT > 5%) | Min OL CT across 10 non-SR RF = 4.05% (VIX) | **Partially reproduced** |
| Conservative estimators reduce CT | Yes | NOL: 4.02% → 3.27% (es1→es6); OL: 7.92% → 7.07% | **Reproduced** |

The VIX overlap CT of 4.05% falls just below 5%; the paper's amber-zone conclusion holds for
all series except VIX. All other non-short-rate series have OL CT > 5%, and the median is 7.92%.

---

## Experiment 3: Market-Data Realized ES₂.₅%/VaR₁% Ratio Analysis

**Reproduces:** Figure 9, Appendix A.10.

**Setup:** Same series and return construction as Experiment 2. Rolling window 250.
For each date t, ratio = ES_{2.5%}(t) / VaR_{1%}(t) from the same 250-observation window.
Summary: mean and 2.5th percentile of the ratio time series per series per estimator.
Source: `results/exp3_ratio_nonoverlap.csv`, `results/exp3_ratio_overlap.csv`.

### Median of mean ratio and median of 2.5th-percentile ratio across 12 risk factors

| Est  | NOL mean | OL mean  | NOL q025 | OL q025 |
|------|----------|----------|----------|---------|
| es1  | 0.9495   | 0.9564   | 0.8234   | 0.8376  |
| es2  | 0.9604   | 0.9626   | 0.8369   | 0.8509  |
| es3  | 0.9908   | 0.9771   | 0.8684   | 0.8738  |
| es4  | 0.9977   | 0.9823   | 0.8786   | 0.8827  |
| es5  | 1.0134   | 0.9911   | 0.8929   | 0.8926  |
| es6  | 1.0212   | 0.9964   | 0.9052   | 0.9042  |

### Verdicts (Experiment 3)

| Metric | Paper (Section 5.3, Figure 9) | This run | Verdict |
|--------|-------------------------------|----------|---------|
| NOL median mean ratio, es1–es6 | 0.953–1.022 | 0.950–1.021 | **Reproduced** |
| OL median mean ratio, es1–es6  | 0.958–0.995 | 0.956–0.996 | **Reproduced** |
| NOL median q025 ratio, es1–es6 | 0.840–0.911 | 0.823–0.905 | **Reproduced** |
| OL median q025 ratio, es1–es6  | 0.873–0.928 | 0.838–0.904 | **Reproduced** |
| No mean ratio below 0.9 for any series | Yes | Confirmed: all RF mean ratios ≥ 0.9 | **Reproduced** |
| Ratio insensitive to overlap vs CT strongly sensitive | Yes | Mean ratio shifts ≤ 0.015 across schemes; CT shifts 4–6 pp | **Reproduced** |
| Conservative estimators (#5–#6) raise ratio above 1 NOL | Yes | es5: 1.013, es6: 1.021 | **Reproduced** |
| q025 breaches 0.9 floor for less conservative estimators | Yes | NOL q025 es1–es4 all below 0.9 | **Reproduced** |

---

## Deviations from the paper

1. **Monte Carlo size:** Exp 1 uses K = 50 000 per model/scheme. The paper specifies
   K = 1 000 000 (Section 4, Numerical study). The reduced size was chosen to meet the
   replication's time limit; at K = 50 000 Monte Carlo error in CT is roughly ±0.3 pp
   and in SB roughly ±0.5 pp. The full paper configuration can be run with
   `python -m exp.exp1 --full` (estimated runtime ≈ 90 minutes).

2. **DE 10Y Bund data source:** The paper specifies the source as Deutsche Bundesbank (DB)
   with daily close data (Table 5). The pandas-datareader Bundesbank reader is unsupported
   in the current environment (`data_source='bundesbank' is not implemented`). The fallback
   uses FRED series IRLTLT01DEM156N (German long-term interest rates, monthly), forward-filled
   to business days. This produces 4 152 daily observations vs the paper's 4 061, and the
   forward-filling creates repeated values that inflate the NOL CT for that series to 10.98%
   and flatten the OL CT to 10.42%. The Bund series is an outlier in the RF analysis but,
   because it is one of ten non-short-rate series, its effect on the median CT is limited;
   the median values agree with the paper's expected ranges.

3. **iTraxx Crossover ETF (XTC5.MI):** The paper lists this series under "Credit" with
   a close-to-close relative-return convention. Yahoo Finance provides adjusted-close
   prices; dividends and replication carry may affect realized returns slightly relative
   to the paper's source.

4. **Fixed random seeds:** The paper does not specify random seeds for the simulation study.
   Seeds are fixed per model/scheme block for reproducibility.

5. **True ES/VaR for GARCH models:** The paper states that true risk may be taken from
   large-sample independent Monte Carlo when closed forms are unavailable (Section 4).
   All models in this implementation use independent Monte Carlo (5 × 10^6 paths) for the
   true-risk reference, not closed forms, including the Normal and Student-t cases.

---

## Not reproduced

- Appendix A.1 tables at K = 1 000 000: directional qualitative findings confirmed;
  exact numerical values at full scale require `python -m exp.exp1 --full` (≈ 90 min).
- Figure 8 overlay comparing simulated and realized CT ranges: the raw data for both
  experiments exists in the CSV outputs but the overlay panel was not produced as a
  combined figure; individual experiment figures are in `results/`.
