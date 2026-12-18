"""Vectorised portfolio backtester.

Key design rule (no look-ahead): a target weight decided with information up to
the close of day t is held from t to t+1. That is implemented by shifting the
weights one bar before multiplying with returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantlab.costs import CostModel
from quantlab.metrics import summary


@dataclass
class BacktestResult:
    returns: pd.Series            # net daily portfolio returns
    gross_returns: pd.Series      # before costs
    weights: pd.DataFrame         # weights actually held each day
    turnover: pd.Series           # sum |delta w| traded each day
    costs: pd.Series              # cost paid each day (fraction of equity)
    stats: dict = field(default_factory=dict)

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        s = self.stats
        return (
            f"BacktestResult(CAGR={s.get('cagr', np.nan):.2%}, "
            f"Sharpe={s.get('sharpe', np.nan):.2f}, MaxDD={s.get('max_drawdown', np.nan):.2%})"
        )


def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    costs: CostModel | None = None,
    max_gross_leverage: float = 1.0,
    rebalance: str | None = None,
) -> BacktestResult:
    """Simulate holding ``target_weights`` on ``prices``.

    Parameters
    ----------
    prices : close prices, one column per asset.
    target_weights : desired weights decided at each close (same shape as prices).
    costs : transaction cost model; default BIST-like costs.
    max_gross_leverage : scale weights down so sum(|w|) <= this value.
    rebalance : optional pandas offset alias ("W", "ME") to only trade on period ends.
    """
    costs = costs or CostModel()
    prices = prices.sort_index()
    target = target_weights.reindex_like(prices).fillna(0.0)

    if rebalance:
        # keep weights only on the last bar of each period, hold in between
        period_end = target.groupby(target.index.to_period(_period(rebalance))).tail(1).index
        is_end = pd.Series(target.index.isin(period_end), index=target.index)
        target = target.where(is_end, axis=0).ffill().fillna(0.0)

    gross = target.abs().sum(axis=1)
    scale = np.where(gross > max_gross_leverage, max_gross_leverage / gross.replace(0, np.nan), 1.0)
    target = target.mul(pd.Series(scale, index=target.index).fillna(1.0), axis=0)

    asset_ret = prices.pct_change().fillna(0.0)
    held = target.shift(1).fillna(0.0)               # <- no look-ahead
    gross_ret = (held * asset_ret).sum(axis=1)

    turnover = held.diff().abs().sum(axis=1)
    turnover.iloc[0] = held.iloc[0].abs().sum()
    cost = costs.cost(turnover)
    net_ret = gross_ret - cost

    return BacktestResult(
        returns=net_ret,
        gross_returns=gross_ret,
        weights=held,
        turnover=turnover,
        costs=cost,
        stats=summary(net_ret, turnover=turnover),
    )


def _period(alias: str) -> str:
    mapping = {"W": "W", "ME": "M", "M": "M", "QE": "Q", "Q": "Q"}
    if alias not in mapping:
        raise ValueError(f"Unsupported rebalance frequency: {alias}")
    return mapping[alias]
