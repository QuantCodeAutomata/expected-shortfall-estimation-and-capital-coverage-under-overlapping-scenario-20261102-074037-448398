"""
Pytest configuration and shared fixtures.

Market-data fixtures require DATALOADER_API_KEY; they are skipped when the key
is absent and marked with @pytest.mark.market_data.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Custom marker registration
# ---------------------------------------------------------------------------


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "market_data: tests that require live market data (DATALOADER_API_KEY / network)",
    )


# ---------------------------------------------------------------------------
# Synthetic fixture: small fixed P&L sample for unit tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    """Reproducible RNG for all synthetic tests."""
    return np.random.default_rng(2024)


@pytest.fixture(scope="session")
def small_sample(rng: np.random.Generator) -> np.ndarray:
    """250 i.i.d. standard-normal P&L observations (sorted ascending)."""
    s = rng.standard_normal(250)
    return np.sort(s)


@pytest.fixture(scope="session")
def batch_samples(rng: np.random.Generator) -> np.ndarray:
    """1 000 × 250 sorted standard-normal samples for batch tests."""
    s = rng.standard_normal((1_000, 250))
    return np.sort(s, axis=1)


# ---------------------------------------------------------------------------
# Market-data session fixture (cached, skipped without credentials)
# ---------------------------------------------------------------------------


def _api_key_available() -> bool:
    from dotenv import load_dotenv
    load_dotenv()
    return bool(os.getenv("DATALOADER_API_KEY"))


@pytest.fixture(scope="session")
def risk_factor_data():
    """Load a tiny slice of risk-factor data once per session and cache it.

    Only 2 years of S&P 500 data are fetched; windows are scaled proportionally.
    The result is cached under .pytest_cache/d/risk_factor_slice so subsequent
    runs do not repeat the download.
    """
    pytest.importorskip("dotenv")
    if not _api_key_available():
        pytest.skip("DATALOADER_API_KEY not set — skipping market-data tests")

    from data.data_loader import load_risk_factors
    return load_risk_factors()
