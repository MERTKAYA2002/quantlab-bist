import numpy as np
import pandas as pd
import pytest

from quantlab import metrics as m


def test_max_drawdown_known_path():
    r = pd.Series([0.10, -0.50, 0.20])           # 1 -> 1.1 -> 0.55 -> 0.66
    assert m.max_drawdown(r) == pytest.approx(-0.5)


def test_sharpe_scale_invariant_and_sign():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 2000))
    assert m.sharpe_ratio(r) == pytest.approx(m.sharpe_ratio(r * 3))
    assert m.sharpe_ratio(-r) == pytest.approx(-m.sharpe_ratio(r))


def test_cagr_constant_growth():
    r = pd.Series([0.001] * 252)
    assert m.cagr(r) == pytest.approx(1.001**252 - 1)


def test_cvar_at_least_var():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.standard_t(4, 5000) * 0.01)
    assert m.historical_cvar(r) >= m.historical_var(r) > 0


def test_parametric_var_close_to_historical_for_normal():
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0, 0.02, 200_000))
    assert m.parametric_var(r) == pytest.approx(m.historical_var(r), rel=0.02)
