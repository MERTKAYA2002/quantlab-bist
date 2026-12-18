"""Performance and risk statistics for daily return series."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

TRADING_DAYS = 252


def cagr(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    equity = (1 + returns).prod()
    years = len(returns) / periods
    if years <= 0 or equity <= 0:
        return float("nan")
    return equity ** (1 / years) - 1


def annual_volatility(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    return returns.std(ddof=1) * np.sqrt(periods)


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0, periods: int = TRADING_DAYS) -> float:
    """Annualised Sharpe. ``risk_free`` is an annual rate."""
    excess = returns - risk_free / periods
    sd = excess.std(ddof=1)
    return float("nan") if sd == 0 or np.isnan(sd) else excess.mean() / sd * np.sqrt(periods)


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0, periods: int = TRADING_DAYS) -> float:
    excess = returns - risk_free / periods
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return float("nan") if downside == 0 else excess.mean() / downside * np.sqrt(periods)


def drawdown_series(returns: pd.Series) -> pd.Series:
    equity = (1 + returns).cumprod()
    return equity / equity.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min())


def calmar_ratio(returns: pd.Series) -> float:
    mdd = max_drawdown(returns)
    return float("nan") if mdd == 0 else cagr(returns) / abs(mdd)


def historical_var(returns: pd.Series, level: float = 0.95) -> float:
    """One-day historical Value-at-Risk, reported as a positive loss."""
    return float(-np.quantile(returns.dropna(), 1 - level))


def historical_cvar(returns: pd.Series, level: float = 0.95) -> float:
    """Expected shortfall: mean loss beyond the VaR threshold."""
    r = returns.dropna()
    cutoff = np.quantile(r, 1 - level)
    return float(-r[r <= cutoff].mean())


def parametric_var(returns: pd.Series, level: float = 0.95) -> float:
    """Gaussian VaR: -(mu + z * sigma)."""
    z = sps.norm.ppf(1 - level)
    return float(-(returns.mean() + z * returns.std(ddof=1)))


def hit_rate(returns: pd.Series) -> float:
    active = returns[returns != 0]
    return float("nan") if active.empty else float((active > 0).mean())


def summary(returns: pd.Series, turnover: pd.Series | None = None) -> dict:
    """Dictionary of the standard tear-sheet statistics."""
    out = {
        "cagr": cagr(returns),
        "ann_vol": annual_volatility(returns),
        "sharpe": sharpe_ratio(returns),
        "sortino": sortino_ratio(returns),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar_ratio(returns),
        "var_95": historical_var(returns),
        "cvar_95": historical_cvar(returns),
        "hit_rate": hit_rate(returns),
        "skew": float(returns.skew()),
        "kurtosis": float(returns.kurt()),
    }
    if turnover is not None:
        out["ann_turnover"] = float(turnover.mean() * TRADING_DAYS)
    return out


def format_summary(stats: dict) -> str:
    pct = {"cagr", "ann_vol", "max_drawdown", "var_95", "cvar_95", "hit_rate"}
    lines = []
    for k, v in stats.items():
        lines.append(f"{k:>14}: {v:8.2%}" if k in pct else f"{k:>14}: {v:8.2f}")
    return "\n".join(lines)
