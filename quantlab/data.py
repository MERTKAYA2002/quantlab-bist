"""Price data: CSV loading, optional Yahoo Finance download, synthetic markets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_csv(path: str | Path, date_col: str = "Date") -> pd.DataFrame:
    """Load a wide CSV (one column per ticker) of close prices indexed by date."""
    df = pd.read_csv(path, parse_dates=[date_col], index_col=date_col)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.astype(float).ffill().dropna(how="all")


def download_yahoo(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted close prices with yfinance (optional dependency).

    BIST tickers use the ``.IS`` suffix, e.g. ``THYAO.IS``, ``ASELS.IS``.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional path
        raise ImportError("pip install yfinance  (or: pip install -e .[data])") from exc

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    return prices.ffill().dropna(how="all")


def synthetic_prices(
    n_assets: int = 5,
    n_days: int = 1000,
    seed: int = 42,
    start: str = "2020-01-01",
    annual_drift: float = 0.08,
    annual_vol: float = 0.30,
    correlation: float = 0.3,
) -> pd.DataFrame:
    """Correlated geometric Brownian motion prices on business days.

    Used for tests and for running the demo without internet access.
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    corr = np.full((n_assets, n_assets), correlation)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)
    shocks = rng.standard_normal((n_days, n_assets)) @ chol.T
    log_ret = (annual_drift - 0.5 * annual_vol**2) * dt + annual_vol * np.sqrt(dt) * shocks
    prices = 100 * np.exp(np.cumsum(log_ret, axis=0))
    index = pd.bdate_range(start, periods=n_days)
    cols = [f"ASSET{i + 1}" for i in range(n_assets)]
    return pd.DataFrame(prices, index=index, columns=cols)


def synthetic_pair(n_days: int = 1000, seed: int = 7, hedge_ratio: float = 1.5) -> pd.DataFrame:
    """Two cointegrated price series: Y = beta * X + mean-reverting (OU) spread."""
    rng = np.random.default_rng(seed)
    x = 50 + np.cumsum(rng.normal(0, 1, n_days))
    spread = np.zeros(n_days)
    theta, sigma = 0.1, 1.0
    for t in range(1, n_days):
        spread[t] = spread[t - 1] - theta * spread[t - 1] + sigma * rng.normal()
    y = hedge_ratio * x + 10 + spread
    index = pd.bdate_range("2020-01-01", periods=n_days)
    return pd.DataFrame({"X": x, "Y": y}, index=index)
