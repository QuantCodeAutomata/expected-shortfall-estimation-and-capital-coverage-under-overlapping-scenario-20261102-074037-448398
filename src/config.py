"""
Configuration parameters for all experiments.
Paper: "Expected shortfall estimation and capital coverage under overlapping scenarios"

All parameters are module-level variables grouped by experiment.
"""

# ---------------------------------------------------------------------------
# Shared estimation parameters (Section 2.2 and 3)
# ---------------------------------------------------------------------------

N_SAMPLE = 250              # Learning sample size n; paper Section 4
ES_ALPHA = 0.025            # ES confidence level 2.5%; paper Section 2.2
VAR_ALPHA = 0.01            # VaR benchmark confidence level 1%; paper Section 2.2
OVERLAP_WINDOW = 10         # Overlapping window length in days; paper Section 4
XI_ESTIMATOR = 1 / 3        # Shape parameter xi for estimators #5 and #6; paper Section 2.2

# ---------------------------------------------------------------------------
# Exp 1 – Monte Carlo simulation parameters (Section 4)
# ---------------------------------------------------------------------------

# Monte Carlo replication count
K_MC_PAPER = 1_000_000      # Paper's Monte Carlo size K; paper Section 4
K_MC_RUN = 50_000           # Reduced run size to fit time limit (full: see K_MC_PAPER)

GARCH_BURNIN = 500          # GARCH burn-in observations; paper Section 4

# GARCH parameter set 1
GARCH1_OMEGA = 4e-6         # omega_1; paper Section 4
GARCH1_ALPHA = 0.17         # alpha_1; paper Section 4
GARCH1_BETA = 0.80          # beta_1; paper Section 4

# GARCH parameter set 2
GARCH2_OMEGA = 1e-5         # omega_2; paper Section 4
GARCH2_ALPHA = 0.05         # alpha_2; paper Section 4
GARCH2_BETA = 0.94          # beta_2; paper Section 4

STUDENT_NU = 5              # Degrees of freedom for Student-t distribution; paper Section 4

# NIG parameter pairs (alpha_nig, beta_nig); paper Section 4
NIG_PARAMS = [
    (0.4, 0.14),
    (0.4, -0.14),
    (0.55, 0.3025),
    (0.55, -0.3025),
    (0.4, 0.22),
    (0.4, -0.22),
]

# Negative GPD tail-shape values; paper Section 4
GPD_XI_VALUES = [1 / 4, 1 / 3]

# Random seed base for reproducibility; not specified in the paper
MC_SEED_BASE = 42

# ---------------------------------------------------------------------------
# Exp 2 – Market-data capital coverage (Section 5)
# ---------------------------------------------------------------------------

# Rolling estimation window; paper Section 5
ROLLING_WINDOW = 250        # n = 250 prior observations

# Date range for market data; paper Table 5
MARKET_START_DATE = "2010-01-04"
MARKET_END_DATE = "2025-12-31"
SOFR_START_DATE = "2018-04-02"   # SOFR series starts later; paper Table 5

# Fama-French portfolio data range; paper Section 5
FF_START_DATE = "2010-01-01"
FF_END_DATE = "2025-12-31"

# FF portfolio excluded due to incomplete records; paper Section 5
FF_EXCLUDED_PORTFOLIO = "ME9 BM10"

# ---------------------------------------------------------------------------
# Exp 3 – ES/VaR ratio (Section 5.3)
# ---------------------------------------------------------------------------

# Supervisory floor for ES/VaR ratio; paper Section 5.3
RATIO_FLOOR = 0.9           # Minimum acceptable ES/VaR ratio
RATIO_SCALE_VAR = 2.5       # VaR scale factor for visualization alignment; paper Figure 9

# ---------------------------------------------------------------------------
# Safety-zone thresholds for CT classification (Section 3)
# ---------------------------------------------------------------------------

CT_GREEN_MAX = 0.05         # CT <= 5% is green/safe zone; paper Section 3
CT_AMBER_MAX = 0.10         # 5% < CT <= 10% is amber zone; paper Section 3
# CT > 10% is red zone

# Undercoverage probability thresholds; paper Section 3 / Table 3
UP_THRESHOLD_5 = 0.95       # 1 - 5% => ES < 0.95*ES_true
UP_THRESHOLD_10 = 0.90      # 1 - 10% => ES < 0.90*ES_true

# CT search grid resolution; not specified in the paper
CT_GRID_N = 5_000           # Number of beta grid points for CT search
