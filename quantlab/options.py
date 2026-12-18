"""European option pricing (Black-Scholes-Merton), Greeks and implied volatility."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


@dataclass(frozen=True)
class Option:
    spot: float
    strike: float
    maturity: float          # years
    rate: float              # continuously compounded risk-free rate
    vol: float               # annual volatility
    kind: str = "call"       # "call" or "put"
    dividend: float = 0.0    # continuous dividend yield

    def __post_init__(self):
        if self.kind not in ("call", "put"):
            raise ValueError("kind must be 'call' or 'put'")
        if self.maturity <= 0 or self.vol <= 0 or self.spot <= 0 or self.strike <= 0:
            raise ValueError("spot, strike, maturity and vol must be positive")


def _d1_d2(o: Option) -> tuple[float, float]:
    sqrt_t = np.sqrt(o.maturity)
    d1 = (np.log(o.spot / o.strike) + (o.rate - o.dividend + 0.5 * o.vol**2) * o.maturity) / (o.vol * sqrt_t)
    return d1, d1 - o.vol * sqrt_t


def price(o: Option) -> float:
    d1, d2 = _d1_d2(o)
    df_r, df_q = np.exp(-o.rate * o.maturity), np.exp(-o.dividend * o.maturity)
    if o.kind == "call":
        return o.spot * df_q * norm.cdf(d1) - o.strike * df_r * norm.cdf(d2)
    return o.strike * df_r * norm.cdf(-d2) - o.spot * df_q * norm.cdf(-d1)


def greeks(o: Option) -> dict[str, float]:
    """Delta, gamma, vega (per 1.00 vol), theta (per year), rho (per 1.00 rate)."""
    d1, d2 = _d1_d2(o)
    sqrt_t = np.sqrt(o.maturity)
    df_r, df_q = np.exp(-o.rate * o.maturity), np.exp(-o.dividend * o.maturity)
    pdf = norm.pdf(d1)
    gamma = df_q * pdf / (o.spot * o.vol * sqrt_t)
    vega = o.spot * df_q * pdf * sqrt_t
    common_theta = -o.spot * df_q * pdf * o.vol / (2 * sqrt_t)
    if o.kind == "call":
        delta = df_q * norm.cdf(d1)
        theta = common_theta - o.rate * o.strike * df_r * norm.cdf(d2) + o.dividend * o.spot * df_q * norm.cdf(d1)
        rho = o.strike * o.maturity * df_r * norm.cdf(d2)
    else:
        delta = -df_q * norm.cdf(-d1)
        theta = common_theta + o.rate * o.strike * df_r * norm.cdf(-d2) - o.dividend * o.spot * df_q * norm.cdf(-d1)
        rho = -o.strike * o.maturity * df_r * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(market_price: float, o: Option, low: float = 1e-4, high: float = 5.0) -> float:
    """Solve price(vol) = market_price with Brent's method (robust, bracketed)."""
    def f(v: float) -> float:
        return price(Option(o.spot, o.strike, o.maturity, o.rate, v, o.kind, o.dividend)) - market_price

    if f(low) * f(high) > 0:
        raise ValueError("market price outside no-arbitrage bounds for the vol bracket")
    return brentq(f, low, high, xtol=1e-10)


def monte_carlo_price(o: Option, n_paths: int = 200_000, seed: int = 0) -> tuple[float, float]:
    """MC price with antithetic variates. Returns (price, standard error)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths // 2)
    z = np.concatenate([z, -z])
    drift = (o.rate - o.dividend - 0.5 * o.vol**2) * o.maturity
    st = o.spot * np.exp(drift + o.vol * np.sqrt(o.maturity) * z)
    payoff = np.maximum(st - o.strike, 0) if o.kind == "call" else np.maximum(o.strike - st, 0)
    disc = np.exp(-o.rate * o.maturity) * payoff
    return float(disc.mean()), float(disc.std(ddof=1) / np.sqrt(n_paths))
