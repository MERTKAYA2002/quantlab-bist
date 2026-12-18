import numpy as np
import pytest

from quantlab.options import Option, greeks, implied_vol, monte_carlo_price, price


def test_known_textbook_value():
    # Hull: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    c = price(Option(42, 40, 0.5, 0.10, 0.20, "call"))
    p = price(Option(42, 40, 0.5, 0.10, 0.20, "put"))
    assert c == pytest.approx(4.76, abs=0.01)
    assert p == pytest.approx(0.81, abs=0.01)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(q):
    S, K, T, r, v = 100, 95, 0.75, 0.4, 0.45     # high TRY-like rate
    c = price(Option(S, K, T, r, v, "call", q))
    p = price(Option(S, K, T, r, v, "put", q))
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-9)


def test_greeks_match_finite_differences():
    o = Option(100, 100, 1.0, 0.05, 0.25, "call")
    g = greeks(o)
    h = 1e-4
    up = price(Option(100 + h, 100, 1.0, 0.05, 0.25))
    dn = price(Option(100 - h, 100, 1.0, 0.05, 0.25))
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), rel=1e-5)
    assert g["gamma"] == pytest.approx((up - 2 * price(o) + dn) / h**2, rel=1e-3)
    vu = price(Option(100, 100, 1.0, 0.05, 0.25 + h))
    vd = price(Option(100, 100, 1.0, 0.05, 0.25 - h))
    assert g["vega"] == pytest.approx((vu - vd) / (2 * h), rel=1e-5)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_vol_round_trip(kind):
    o = Option(100, 110, 0.5, 0.03, 0.37, kind)
    assert implied_vol(price(o), o) == pytest.approx(0.37, abs=1e-8)


def test_monte_carlo_within_3_standard_errors():
    o = Option(100, 105, 1.0, 0.05, 0.3, "call")
    mc, se = monte_carlo_price(o, n_paths=400_000)
    assert abs(mc - price(o)) < 3 * se
