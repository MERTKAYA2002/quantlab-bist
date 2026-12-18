"""Portfolio construction from a covariance matrix."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def shrink_covariance(returns: pd.DataFrame, shrinkage: float = 0.1) -> pd.DataFrame:
    """Shrink the sample covariance toward its diagonal (simple Ledoit-Wolf style)."""
    sample = returns.cov()
    target = np.diag(np.diag(sample))
    shrunk = (1 - shrinkage) * sample.to_numpy() + shrinkage * target
    return pd.DataFrame(shrunk, index=sample.index, columns=sample.columns)


def inverse_volatility(cov: pd.DataFrame) -> pd.Series:
    inv = 1 / np.sqrt(np.diag(cov))
    return pd.Series(inv / inv.sum(), index=cov.index)


def min_variance(cov: pd.DataFrame, long_only: bool = True) -> pd.Series:
    """Global minimum-variance portfolio (fully invested)."""
    n = len(cov)
    c = cov.to_numpy()
    bounds = [(0.0, 1.0)] * n if long_only else [(-1.0, 1.0)] * n
    res = minimize(
        lambda w: w @ c @ w,
        x0=np.full(n, 1 / n),
        jac=lambda w: 2 * c @ w,
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        method="SLSQP",
    )
    if not res.success:
        raise RuntimeError(f"min-variance optimisation failed: {res.message}")
    return pd.Series(res.x, index=cov.index)


def risk_parity(cov: pd.DataFrame, tol: float = 1e-10) -> pd.Series:
    """Equal risk contribution weights (long only, sum to 1)."""
    c = cov.to_numpy()
    n = len(c)

    def objective(w):
        port_var = w @ c @ w
        rc = w * (c @ w) / port_var          # fraction of risk from each asset
        return ((rc - 1 / n) ** 2).sum()

    res = minimize(
        objective,
        x0=np.full(n, 1 / n),
        bounds=[(1e-6, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        method="SLSQP",
        options={"ftol": tol, "maxiter": 1000},
    )
    return pd.Series(res.x / res.x.sum(), index=cov.index)


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    w = weights.to_numpy()
    c = cov.to_numpy()
    return pd.Series(w * (c @ w) / (w @ c @ w), index=weights.index)


def rolling_allocation(
    prices: pd.DataFrame, method: str = "risk_parity", window: int = 126, rebalance: str = "ME"
) -> pd.DataFrame:
    """Recompute weights at each period end using only the trailing window."""
    builders = {"risk_parity": risk_parity, "min_variance": min_variance, "inverse_vol": inverse_volatility}
    build = builders[method]
    rets = prices.pct_change()
    period = {"ME": "M", "W": "W", "QE": "Q"}[rebalance]
    ends = rets.groupby(rets.index.to_period(period)).tail(1).index
    weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    for date in ends:
        hist = rets.loc[:date].tail(window).dropna()
        if len(hist) < window // 2:
            continue
        weights.loc[date] = build(shrink_covariance(hist)).to_numpy()
    return weights.ffill().fillna(0.0)
