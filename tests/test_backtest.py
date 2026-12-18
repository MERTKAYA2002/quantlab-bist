import numpy as np
import pandas as pd
import pytest

from quantlab.backtest import run_backtest
from quantlab.costs import CostModel
from quantlab.data import synthetic_prices


def test_buy_and_hold_matches_asset_return():
    prices = synthetic_prices(n_assets=1, n_days=300)
    w = pd.DataFrame(1.0, index=prices.index, columns=prices.columns)
    res = run_backtest(prices, w, CostModel.zero())
    expected = prices.iloc[-1, 0] / prices.iloc[0, 0]
    assert res.equity.iloc[-1] == pytest.approx(expected, rel=1e-10)


def test_no_lookahead_perfect_foresight_is_not_rewarded():
    """A signal that 'knows' today's return must not earn it in the backtest."""
    prices = synthetic_prices(n_assets=1, n_days=500, seed=1)
    today_ret = prices.pct_change()
    cheating = np.sign(today_ret).fillna(0.0)         # uses close of the same day
    res = run_backtest(prices, cheating, CostModel.zero())
    # if look-ahead leaked, Sharpe would be enormous (> 10)
    assert abs(res.stats["sharpe"]) < 3


def test_costs_reduce_returns_by_turnover_times_rate():
    prices = synthetic_prices(n_assets=2, n_days=200)
    rng = np.random.default_rng(0)
    w = pd.DataFrame(rng.uniform(-0.5, 0.5, prices.shape), index=prices.index, columns=prices.columns)
    cm = CostModel(commission_rate=0.001, bsmv_rate=0.05, slippage_bps=10)
    gross = run_backtest(prices, w, CostModel.zero())
    net = run_backtest(prices, w, cm)
    diff = gross.returns - net.returns
    assert np.allclose(diff, net.turnover * cm.rate_per_turnover)
    assert cm.rate_per_turnover == pytest.approx(0.001 * 1.05 + 0.001)


def test_leverage_cap():
    prices = synthetic_prices(n_assets=3, n_days=100)
    w = pd.DataFrame(2.0, index=prices.index, columns=prices.columns)
    res = run_backtest(prices, w, CostModel.zero(), max_gross_leverage=1.5)
    assert res.weights.abs().sum(axis=1).max() == pytest.approx(1.5)


def test_monthly_rebalance_trades_only_at_month_end():
    prices = synthetic_prices(n_assets=2, n_days=300)
    rng = np.random.default_rng(3)
    w = pd.DataFrame(rng.uniform(0, 0.5, prices.shape), index=prices.index, columns=prices.columns)
    res = run_backtest(prices, w, CostModel.zero(), rebalance="ME")
    trading_days = res.turnover[res.turnover > 0].index
    assert len(trading_days) <= 16   # ~14 month ends + initial entry
