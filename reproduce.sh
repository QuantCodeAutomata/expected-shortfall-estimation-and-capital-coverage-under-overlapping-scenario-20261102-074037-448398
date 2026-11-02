#!/usr/bin/env bash
# Run all experiments and tests.
# Results are written to results/.
set -u

echo "=== Tests (no live API calls) ==="
python -m pytest -m "not market_data" -q

echo ""
echo "=== Experiment 1: Monte Carlo simulation (K=50 000) ==="
python -m exp.exp1

echo ""
echo "=== Experiment 2: Market-data CT coverage ==="
python -m exp.exp2

echo ""
echo "=== Experiment 3: Market-data ES/VaR ratio ==="
python -m exp.exp3

echo ""
echo "Done. Results are in results/."
