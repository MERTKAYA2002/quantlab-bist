import numpy as np
import pandas as pd
import pytest

from quantlab import portfolio as pf
from quantlab import strategies as st
from quantlab.backtest import run_backtest
from quantlab.costs import CostModel
from quantlab.data import synthetic_pair, synthetic_prices
from quantlab.walkforward import walk_forward


@pytest.fixture
def prices():
    return synthetic_prices(n_assets=6, n_days=800)


@pytest.mark.parametrize("name", list(st.STRATEGIES))
def test_strategies_return_aligned_finite_weights(prices, name):
    w = st.STRATEGIES[name](prices)
    assert w.shape == prices.shape
    assert np.isfinite(w.to_numpy()).all()


def test_strategy_weights_do_not_change_when_future_data_is_removed(prices):
    """Causality check: weights at date t must not depend on prices after t."""
    cut = 600
    for fn in st.STRATEGIES.values():
        full = fn(prices)
        partial = fn(prices.iloc[:cut])
        pd.testing.assert_frame_equal(full.iloc[:cut], partial, check_freq=False)


def test_xs_momentum_is_dollar_neutral(prices):
    w = st.cross_sectional_momentum(prices).iloc[300:]
    assert np.allclose(w.sum(axis=1), 0, atol=1e-12)


def test_pairs_recovers_hedge_ratio_and_profits():
    p = synthetic_pair(n_days=1500, hedge_ratio=1.5)
    beta = st.rolling_hedge_ratio(p["Y"], p["X"], 250).dropna()
    assert beta.median() == pytest.approx(1.5, abs=0.15)
    res = run_backtest(p, st.pairs_trading(p, "Y", "X"), CostModel.zero())
    assert res.stats["sharpe"] > 0.5


def test_risk_parity_equalises_contributions(prices):
    cov = prices.pct_change().dropna().cov()
    w = pf.risk_parity(cov)
    rc = pf.risk_contributions(w, cov)
    assert w.sum() == pytest.approx(1)
    assert np.allclose(rc, 1 / len(rc), atol=1e-3)


def test_min_variance_beats_equal_weight(prices):
    cov = prices.pct_change().dropna().cov()
    w = pf.min_variance(cov).to_numpy()
    eq = np.full(len(w), 1 / len(w))
    c = cov.to_numpy()
    assert w @ c @ w <= eq @ c @ eq + 1e-12
    assert (w >= -1e-9).all()


def test_walk_forward_runs_out_of_sample_only(prices):
    wf = walk_forward(prices, st.time_series_momentum, {"lookback": [20, 60]}, train_days=300, test_days=100)
    assert wf.oos_returns.index[0] == prices.index[300]
    assert len(wf.oos_returns) == len(prices) - 300
    assert set(wf.chosen_params["lookback"]) <= {20, 60}
