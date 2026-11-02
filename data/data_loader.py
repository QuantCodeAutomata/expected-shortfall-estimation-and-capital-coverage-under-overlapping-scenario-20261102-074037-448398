"""
Market data loader for Experiments 2 and 3.

Sources:
 - Yahoo Finance: equity, FX, commodity, credit-ETF series (yfinance)
 - FRED via pandas_datareader: US Treasury rates, SOFR
 - Bundesbank via pandas_datareader: DE 10Y Bund yield
 - Kenneth French data library: Fama-French 100 portfolios

Return conventions follow paper Section 5:
 - absolute returns for interest-rate and credit series
 - relative returns for equity, FX, and commodity series
 - Fama-French returns are used as supplied (already daily relative returns)
"""

from __future__ import annotations

import io
import logging
import os
import zipfile
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import pandas_datareader.data as pdr
from dotenv import load_dotenv

from src.config import (
    FF_END_DATE,
    FF_EXCLUDED_PORTFOLIO,
    FF_START_DATE,
    MARKET_END_DATE,
    MARKET_START_DATE,
    SOFR_START_DATE,
)

load_dotenv()

log = logging.getLogger(__name__)

ReturnType = Literal["absolute", "relative"]

# ---------------------------------------------------------------------------
# Series metadata
# ---------------------------------------------------------------------------

RISK_FACTOR_META: list[dict] = [
    {
        "name": "SOFR",
        "source": "FRED",
        "ticker": "SOFR",
        "asset_class": "rate",
        "return_type": "absolute",
        "start": SOFR_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "US 1M Bill",
        "source": "FRED",
        "ticker": "DGS1MO",
        "asset_class": "rate",
        "return_type": "absolute",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "US 2Y Note",
        "source": "FRED",
        "ticker": "DGS2",
        "asset_class": "rate",
        "return_type": "absolute",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "US 10Y Note",
        "source": "FRED",
        "ticker": "DGS10",
        "asset_class": "rate",
        "return_type": "absolute",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "DE 10Y Bund",
        "source": "FRED",
        "ticker": "IRLTLT01DEM156N",
        "asset_class": "rate",
        "return_type": "absolute",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "iTraxx ETF (XTC5)",
        "source": "Yahoo",
        "ticker": "XTC5.MI",
        "asset_class": "credit",
        "return_type": "relative",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "S&P 500",
        "source": "Yahoo",
        "ticker": "^GSPC",
        "asset_class": "equity",
        "return_type": "relative",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "VIX",
        "source": "Yahoo",
        "ticker": "^VIX",
        "asset_class": "equity",
        "return_type": "relative",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "EUR/USD",
        "source": "Yahoo",
        "ticker": "EURUSD=X",
        "asset_class": "fx",
        "return_type": "relative",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "USD/JPY",
        "source": "Yahoo",
        "ticker": "JPY=X",
        "asset_class": "fx",
        "return_type": "relative",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "Brent Oil",
        "source": "Yahoo",
        "ticker": "BZ=F",
        "asset_class": "commodity",
        "return_type": "relative",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
    {
        "name": "Gold",
        "source": "Yahoo",
        "ticker": "GC=F",
        "asset_class": "commodity",
        "return_type": "relative",
        "start": MARKET_START_DATE,
        "end": MARKET_END_DATE,
    },
]

# Short-rate series names (used for visualization markers in paper Figure 7)
SHORT_RATE_SERIES = {"SOFR", "US 1M Bill"}


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------


def _download_yahoo(ticker: str, start: str, end: str) -> pd.Series:
    """Download adjusted close prices from Yahoo Finance."""
    data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError(f"No data returned from Yahoo Finance for {ticker}")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.squeeze()
    close.name = ticker
    log.info("Yahoo %s: %d rows, %s–%s", ticker, len(close), close.index[0].date(), close.index[-1].date())
    return close.dropna()


def _download_fred(series_id: str, start: str, end: str) -> pd.Series:
    """Download a FRED series via pandas_datareader."""
    s = pdr.DataReader(series_id, "fred", start=start, end=end)[series_id]
    s = s.dropna()
    if s.empty:
        raise ValueError(f"No data from FRED for {series_id}")
    log.info("FRED %s: %d rows, %s–%s", series_id, len(s), s.index[0].date(), s.index[-1].date())
    return s


def _to_daily_returns(prices: pd.Series, return_type: ReturnType) -> pd.Series:
    """Compute 1-day returns from a price/level series."""
    if return_type == "absolute":
        return prices.diff().dropna()
    else:
        return prices.pct_change().dropna()


def _download_bundesbank_bund10y(start: str, end: str) -> pd.Series:
    """Attempt Bundesbank reader; fall back to FRED monthly forward-filled."""
    # Try pandas_datareader Bundesbank reader for daily German 10Y yield
    bdb_series = "BBDP1.D.I5.3.R1110.A.A"
    try:
        s = pdr.DataReader(bdb_series, "bundesbank", start=start, end=end)
        if not s.empty:
            col = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
            col.name = "DE 10Y Bund"
            col = col.dropna()
            log.info("Bundesbank DE 10Y Bund: %d rows", len(col))
            return col
    except Exception as exc:
        log.warning("Bundesbank reader failed (%s); using FRED monthly proxy", exc)

    # Fallback: FRED IRLTLT01DEM156N (monthly), forward-fill to business days
    s_monthly = pdr.DataReader("IRLTLT01DEM156N", "fred", start=start, end=end)
    idx = pd.bdate_range(start=start, end=end)
    s_daily = s_monthly.reindex(idx).ffill().dropna()
    col = s_daily.iloc[:, 0] if isinstance(s_daily, pd.DataFrame) else s_daily
    col.name = "DE 10Y Bund"
    log.info("FRED DE 10Y Bund (monthly forward-filled): %d rows", len(col))
    return col


# ---------------------------------------------------------------------------
# Fama-French portfolio loader
# ---------------------------------------------------------------------------

FF_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "100_Portfolios_10x10_Daily_CSV.zip"
)


def _load_ff_portfolios(start: str, end: str) -> pd.DataFrame:
    """Download and parse Fama-French 100 portfolios (daily value-weighted returns).

    Returns a DataFrame of shape (T, <=100) with daily returns in decimal form.
    The excluded portfolio ME9 BM10 is dropped.

    Parsing strategy: locate the column-header line (starts with ',' and contains
    'BM'), then read only the first data section (value-weighted daily returns).
    """
    log.info("Downloading Fama-French 100 portfolios...")
    resp = requests.get(FF_URL, timeout=120)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = next(
            n for n in zf.namelist() if n.lower().endswith(".csv")
        )
        raw = zf.read(csv_name).decode("latin-1")

    lines = raw.splitlines()

    # Locate the column-header line: starts with ',' (empty index label) and
    # contains portfolio name token 'BM'.  This is the line immediately before
    # the numeric YYYYMMDD rows in the first (value-weighted) section.
    header_idx: int | None = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(",") and "BM" in stripped:
            header_idx = i
            break

    if header_idx is None:
        raise ValueError(
            "Cannot locate FF portfolio column-header line in downloaded ZIP. "
            "The file format may have changed."
        )

    # Find end of the first data section: next non-empty line that does not
    # start with a digit (date row) and is not the column-header.
    section_end: int | None = None
    for i in range(header_idx + 1, len(lines)):
        s = lines[i].strip()
        if s and not s[0].isdigit() and not s.startswith(","):
            section_end = i
            break

    content = "\n".join(lines[header_idx:section_end])
    df = pd.read_csv(
        io.StringIO(content),
        sep=",",         # explicit separator avoids sniffer errors on wide files
        header=0,
        index_col=0,
        na_values=[-99.99, -999],
        low_memory=False,
    )

    # Keep only 8-digit YYYYMMDD rows
    df.index = df.index.astype(str).str.strip()
    mask = df.index.str.match(r"^\d{8}$")
    df = df.loc[mask].copy()
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.sort_index(inplace=True)
    df = df.apply(pd.to_numeric, errors="coerce") / 100.0  # % → decimal
    df = df.dropna(how="all")

    # Filter to requested date range
    df = df.loc[start:end]

    # Drop excluded portfolio
    if FF_EXCLUDED_PORTFOLIO in df.columns:
        df = df.drop(columns=[FF_EXCLUDED_PORTFOLIO])
        log.info("Dropped Fama-French portfolio: %s", FF_EXCLUDED_PORTFOLIO)

    log.info(
        "Fama-French portfolios: %d cols, %d rows, %s–%s",
        df.shape[1], df.shape[0], df.index[0].date(), df.index[-1].date(),
    )
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_risk_factors() -> dict[str, dict]:
    """Load all 12 risk-factor daily return series.

    Returns a dict keyed by series name with fields:
      'returns'     : pd.Series of 1-day returns
      'return_type' : 'absolute' or 'relative'
      'asset_class' : string
      'source'      : string
      'is_short_rate': bool
    """
    result = {}
    for meta in RISK_FACTOR_META:
        name = meta["name"]
        try:
            if meta["source"] == "Yahoo":
                prices = _download_yahoo(meta["ticker"], meta["start"], meta["end"])
            elif meta["source"] == "FRED":
                if name == "DE 10Y Bund":
                    prices = _download_bundesbank_bund10y(meta["start"], meta["end"])
                else:
                    prices = _download_fred(meta["ticker"], meta["start"], meta["end"])
                    prices = prices.asfreq("B").ffill()
            else:
                raise ValueError(f"Unknown source '{meta['source']}' for '{name}'")

            rets = _to_daily_returns(prices, meta["return_type"])
            result[name] = {
                "returns": rets,
                "return_type": meta["return_type"],
                "asset_class": meta["asset_class"],
                "source": meta["source"],
                "is_short_rate": name in SHORT_RATE_SERIES,
            }
            log.info(
                "Loaded '%s': %d daily return obs, %s–%s",
                name, len(rets), rets.index[0].date(), rets.index[-1].date(),
            )
        except Exception as exc:
            log.error("Failed to load '%s': %s", name, exc)
            raise

    return result


def load_ff_portfolios() -> pd.DataFrame:
    """Load Fama-French 100 (minus 1) portfolio daily returns.

    Returns DataFrame of shape (T, 99) in decimal form.
    """
    return _load_ff_portfolios(FF_START_DATE, FF_END_DATE)


def construct_overlapping_returns(
    returns: pd.Series,
    return_type: ReturnType,
    window: int = 10,
) -> pd.Series:
    """Construct 10-day overlapping returns from 1-day returns.

    Parameters
    ----------
    returns : 1-day return series
    return_type : 'absolute' (sum) or 'relative' (compound)
    window : aggregation window (default 10)

    Returns
    -------
    Overlapping 10-day return series aligned to the end date.
    """
    if return_type == "absolute":
        ov = returns.rolling(window).sum().dropna()
    else:
        # Compound: product of (1+r) - 1
        log_rets = np.log1p(returns)
        ov = (np.expm1(log_rets.rolling(window).sum())).dropna()
    ov.name = returns.name
    return ov
