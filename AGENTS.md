# Expected Shortfall Estimation and Capital Coverage — Developer Guide

Paper: Cotter & Hanly (2024), "Expected shortfall estimation and capital coverage under
overlapping scenarios", Journal of Banking & Finance.
https://doi.org/10.1016/j.jbankfin.2024.107212

---

## Repository layout

```
src/
  config.py         — all experiment parameters (UPPER_CASE, one per line with comments)
  estimators.py     — seven estimators (es1–es6, var) + WEIGHTS dict (n=250) + estimate_batch()
  metrics.py        — nine benchmark metrics and compute_CT()
  distributions.py  — static distributions (Normal, t, NIG, GPD) and GARCH simulation
data/
  __init__.py
  data_loader.py    — load_risk_factors(), load_ff_portfolios(), construct_overlapping_returns()
  generate_synthetic.py — batch generator for exp1 Monte Carlo
exp/
  __init__.py
  exp1.py           — Monte Carlo simulation (Section 4)
  exp2.py           — rolling CT coverage on market data (Section 5.1)
  exp3.py           — rolling ES/VaR ratio on market data (Section 5.3)
tests/
  conftest.py       — market_data marker; session-scoped data fixture
  test_estimators.py
  test_distributions.py
  test_metrics.py
results/
  RESULTS.md        — findings, deviations, verdicts; numbers from last run
  exp1_metrics_nonoverlap.csv / exp1_metrics_overlap.csv / exp1_summary.csv
  exp2_ct_nonoverlap.csv / exp2_ct_overlap.csv
  exp3_ratio_nonoverlap.csv / exp3_ratio_overlap.csv
  exp1_fig1–fig4_*.png  exp2_ct_*.png  exp3_ratio_*.png
```

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # DATALOADER_API_KEY and MASSIVE_API_KEY are placeholders
                        # for future extensions; not required for exp2/exp3
```

---

## Running experiments

```bash
python -m exp.exp1              # Monte Carlo, K = 50 000 (≈ 5 min)
python -m exp.exp1 --full       # K = 1 000 000 as in the paper (≈ 90 min)
python -m exp.exp2              # market-data CT coverage (≈ 90 s)
python -m exp.exp3              # market-data ES/VaR ratio (≈ 30 s)
```

Each run overwrites the files in `results/`. After a rerun, check the new
numbers against the verdicts in `results/RESULTS.md` and update them by hand.

---

## Running tests

```bash
python -m pytest -m "not market_data"   # unit/integration tests, no live API calls
python -m pytest                         # includes market_data tests (needs DATALOADER_API_KEY)
```

---

## Conventions

- **All parameters** live in `src/config.py` as module-level UPPER_CASE variables.
  Paper values and run values are kept as adjacent pairs when they differ (e.g.
  `K_MC_PAPER = 1_000_000` and `K_MC_RUN = 50_000`). The `--full` flag in exp1
  selects the paper values.
- **Data loading** happens only in `data/data_loader.py` (market data) and
  `data/generate_synthetic.py` (synthetic). Experiment scripts call these functions;
  they do not fetch data themselves.
- **Estimator convention:** `estimate_batch(sorted_samples, estimator)` takes an
  (K × n) array of *ascending-sorted* samples and returns a (K,) array of positive
  capital estimates. The caller sorts.
- **CT convention:** `compute_CT(estimates, x_tilde)` takes a (T,) array of positive
  capital estimates and a (T,) array of realized returns (losses negative) and returns
  a scalar in (0, 1]. CT is the safe confidence threshold from Table 3.
- **Return types:** `ReturnType.ABSOLUTE` for interest-rate series (first difference);
  `ReturnType.RELATIVE` for equity, FX, commodity (percent change). Overlapping
  10-day construction uses additive sums for absolute and compound returns for relative.
- **API keys** go only in the uncommitted `.env` file. They must never appear in code,
  configuration, logs, or commits.

## Known data-source notes

- DE 10Y Bund: the pandas-datareader Bundesbank reader is unsupported in the current
  environment. The fallback is FRED IRLTLT01DEM156N (monthly, forward-filled to
  business days). See `results/RESULTS.md` Deviations section for impact.
- Fama–French 100 portfolios: downloaded via pandas-datareader `famafrench` reader.
  Portfolio ME9 BM10 is dropped (incomplete records). 99 portfolios remain.
- SOFR: FRED series SOFR (04 Apr 2018 onward; shorter history than other risk factors).

## CT and ratio zones (Section 3, Table 3)

- CT ≤ 5% = green zone (safe)
- 5% < CT ≤ 10% = amber zone
- CT > 10% = red zone (under-coverage)
