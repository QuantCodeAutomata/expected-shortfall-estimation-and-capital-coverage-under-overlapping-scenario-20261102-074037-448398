# Expected Shortfall Estimation and Capital Coverage under Overlapping Scenarios

**Paper:** Cotter, J. and Hanly, J. (2024). *Expected shortfall estimation and capital coverage under overlapping scenarios.*
Journal of Banking & Finance. [https://doi.org/10.1016/j.jbankfin.2024.107212](https://doi.org/10.1016/j.jbankfin.2024.107212)

**Authors:** John Cotter, James Hanly

This repository replicates the paper's simulation study (Experiment 1) and market-data analyses
(Experiments 2 and 3). The paper studies how overlapping-window scenario construction, serial
dependence, and tail heaviness affect the accuracy and capital adequacy of six order-statistic
Expected Shortfall (ES) estimators under an FRTB-motivated calibration.

---

## Repository layout

```
src/
  config.py         – all experiment parameters (paper sections cited inline)
  estimators.py     – six ES estimators + VaR benchmark; weight vectors for n=250
  metrics.py        – nine benchmark metrics: ME, SE, DE, SB, MB, RB, UP5, UP10, CT
  distributions.py  – static distributions (Normal, t, NIG, GPD) and GARCH simulation
data/
  data_loader.py    – market-data loader: FRED rates, Yahoo Finance, Fama–French portfolios
  generate_synthetic.py – synthetic sample generator for the Monte Carlo study
exp/
  exp1.py           – Monte Carlo comparison of ES estimators
  exp2.py           – market-data rolling CT capital coverage analysis
  exp3.py           – market-data rolling ES/VaR ratio analysis
tests/
  conftest.py       – fixtures and market_data marker
  test_estimators.py
  test_distributions.py
  test_metrics.py
results/            – all output CSV files, figures, and RESULTS.md
```

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY if needed
```

Experiments 2 and 3 download data from Yahoo Finance and FRED; no API key is required for those
sources. DATALOADER_API_KEY and MASSIVE_API_KEY are placeholders for future extensions.

---

## Running the experiments

All commands run from the repository root.

### Experiment 1 — Monte Carlo simulation

```bash
# Reduced run: K = 50 000 replications per model (≈ 5 minutes)
python -m exp.exp1

# Full paper configuration: K = 1 000 000 replications (≈ 90 minutes)
python -m exp.exp1 --full
```

Outputs in `results/`: `exp1_metrics_nonoverlap.csv`, `exp1_metrics_overlap.csv`,
`exp1_summary.csv`, and four figures `exp1_fig1_*.png` – `exp1_fig4_*.png`.

### Experiment 2 — Market-data CT coverage analysis

```bash
python -m exp.exp2
```

Outputs in `results/`: `exp2_ct_nonoverlap.csv`, `exp2_ct_overlap.csv`,
`exp2_ct_risk_factors.png`, `exp2_ct_ff_portfolios.png`.

### Experiment 3 — Market-data ES/VaR ratio analysis

```bash
python -m exp.exp3
```

Outputs in `results/`: `exp3_ratio_nonoverlap.csv`, `exp3_ratio_overlap.csv`,
`exp3_ratio_risk_factors.png`, `exp3_ratio_ff_portfolios.png`.

---

## Running the tests

```bash
# Unit and integration tests (no live API calls)
python -m pytest -m "not market_data"

# Include market-data integration tests (requires DATALOADER_API_KEY)
python -m pytest
```

---

## Reproducing everything

```bash
bash reproduce.sh
```

---

## Data sources

- **Exp 1:** Fully synthetic; no external data required.
- **Exp 2 & 3:** FRED (US Treasury yields, SOFR), Yahoo Finance (equities, FX, commodities),
  Kenneth French data library (100 Portfolios Formed on Size and Book-to-Market).
- DE 10Y Bund: Bundesbank pandas-datareader reader is unsupported in the current environment;
  FRED series IRLTLT01DEM156N (monthly, forward-filled to business days) is used as a proxy.
  See `results/RESULTS.md` for details.
