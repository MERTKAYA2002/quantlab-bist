"""Signal generators. Every function returns target weights (DataFrame,
same index/columns as prices) using only information available at each close."""

from __future__ import annotations

import numpy as np
import pandas as pd


def time_series_momentum(
    prices: pd.DataFrame, lookback: int = 126, vol_target: float | None = 0.15, vol_window: int = 60
) -> pd.DataFrame:
    """Long assets with positive trailing return, short negative ones.

    With ``vol_target`` each asset is sized to the same ex-ante volatility,
    then the book is divided equally across assets.
    """
    signal = np.sign(prices.pct_change(lookback))
    if vol_target is None:
        weights = signal
    else:
        realised = prices.pct_change().rolling(vol_window).std() * np.sqrt(252)
        weights = signal * (vol_target / realised)
    return (weights / prices.shape[1]).replace([np.inf, -np.inf], 0).fillna(0.0)


def moving_average_crossover(prices: pd.DataFrame, fast: int = 20, slow: int = 100) -> pd.DataFrame:
    """Long-only: hold the asset while fast MA > slow MA."""
    if fast >= slow:
        raise ValueError("fast window must be shorter than slow window")
    on = (prices.rolling(fast).mean() > prices.rolling(slow).mean()).astype(float)
    return on / prices.shape[1]


def zscore_mean_reversion(
    prices: pd.DataFrame, window: int = 20, entry: float = 2.0, exit: float = 0.5
) -> pd.DataFrame:
    """Bollinger-style mean reversion with hysteresis (stateful entry/exit)."""
    z = (prices - prices.rolling(window).mean()) / prices.rolling(window).std()
    current = np.zeros(prices.shape[1])
    zv = z.to_numpy()
    out = np.zeros_like(zv)
    for t in range(len(zv)):
        for j in range(zv.shape[1]):
            zt = zv[t, j]
            if np.isnan(zt):
                continue
            if current[j] == 0:
                if zt > entry:
                    current[j] = -1
                elif zt < -entry:
                    current[j] = 1
            elif abs(zt) < exit:
                current[j] = 0
        out[t] = current
    return pd.DataFrame(out, index=prices.index, columns=prices.columns) / prices.shape[1]


def cross_sectional_momentum(
    prices: pd.DataFrame, lookback: int = 252, skip: int = 21, top_quantile: float = 0.3
) -> pd.DataFrame:
    """Classic 12-1 momentum: long the winners, short the losers, dollar neutral."""
    past = prices.shift(skip).pct_change(lookback - skip)
    ranks = past.rank(axis=1, pct=True)
    long = (ranks >= 1 - top_quantile).astype(float)
    short = (ranks <= top_quantile).astype(float)
    long = long.div(long.sum(axis=1).replace(0, np.nan), axis=0)
    short = short.div(short.sum(axis=1).replace(0, np.nan), axis=0)
    return (0.5 * long - 0.5 * short).fillna(0.0)


def rolling_hedge_ratio(y: pd.Series, x: pd.Series, window: int = 60) -> pd.Series:
    """Rolling OLS beta of y on x (with intercept)."""
    cov = y.rolling(window).cov(x)
    var = x.rolling(window).var()
    return cov / var


def pairs_trading(
    prices: pd.DataFrame,
    y_col: str,
    x_col: str,
    window: int = 60,
    entry: float = 2.0,
    exit: float = 0.5,
) -> pd.DataFrame:
    """Statistical-arbitrage pair: trade the z-score of spread = Y - beta * X.

    Long spread = +1 Y, -beta X. Weights are normalised to gross exposure 1.
    """
    y, x = prices[y_col], prices[x_col]
    beta = rolling_hedge_ratio(y, x, window)
    spread = y - beta * x
    z = (spread - spread.rolling(window).mean()) / spread.rolling(window).std()

    state = np.zeros(len(z))
    s = 0.0
    for t, zt in enumerate(z.to_numpy()):
        if np.isnan(zt):
            state[t] = 0.0
            continue
        if s == 0 and zt > entry:
            s = -1.0
        elif s == 0 and zt < -entry:
            s = 1.0
        elif s != 0 and abs(zt) < exit:
            s = 0.0
        state[t] = s

    wy = state * y
    wx = -state * beta * x
    gross = (wy.abs() + wx.abs()).replace(0, np.nan)
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    weights[y_col] = (wy / gross).fillna(0.0)
    weights[x_col] = (wx / gross).fillna(0.0)
    return weights


STRATEGIES = {
    "tsmom": time_series_momentum,
    "ma_cross": moving_average_crossover,
    "mean_reversion": zscore_mean_reversion,
    "xs_momentum": cross_sectional_momentum,
}
