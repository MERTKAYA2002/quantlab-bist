# QuantLab-BIST

[![CI](https://github.com/<your-username>/quantlab-bist/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/quantlab-bist/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A small, **tested** Python toolkit for systematic trading research: a look-ahead-safe
vectorised backtester, a Borsa Istanbul–style transaction cost model, classic
strategies, portfolio construction, walk-forward validation and Black-Scholes
option analytics.

The goal is not a "money-printing" strategy; it is **correct research
infrastructure**, the part that decides whether a backtest result can be trusted.

## Features

| Module | What it does |
|---|---|
| `backtest` | Vectorised portfolio simulator. Weights decided at close *t* are held from *t* to *t+1* (no look-ahead). Leverage cap, weekly/monthly/quarterly rebalancing, turnover and cost accounting. |
| `costs` | Commission + **BSMV (5% tax on commission)** + slippage, in basis points per side. |
| `strategies` | Time-series momentum (vol-targeted), MA crossover, z-score mean reversion with hysteresis, 12-1 cross-sectional momentum (dollar neutral), pairs trading with a rolling OLS hedge ratio. |
| `portfolio` | Shrunk covariance, inverse-volatility, minimum-variance (SLSQP), risk parity (equal risk contribution), rolling out-of-sample allocation. |
| `walkforward` | Rolling train → test parameter selection; stitched out-of-sample returns. |
| `metrics` | CAGR, volatility, Sharpe, Sortino, Calmar, max drawdown, historical/parametric VaR, CVaR, hit rate, skew, kurtosis, turnover. |
| `options` | Black-Scholes-Merton with dividend yield, analytic Greeks, implied volatility (Brent), Monte Carlo with antithetic variates. |
| `cli` | `quantlab backtest ...` and `quantlab option ...` commands. |

## Quick start

```bash
git clone https://github.com/<your-username>/quantlab-bist.git
cd quantlab-bist
pip install -e ".[dev,data]"

pytest                                   # 27 tests
python examples/run_demo.py              # offline demo on synthetic data
python examples/run_demo.py --yahoo THYAO.IS ASELS.IS GARAN.IS AKBNK.IS BIMAS.IS KCHOL.IS EREGL.IS TUPRS.IS
```

CLI:

```bash
quantlab backtest --strategy tsmom --synthetic
quantlab backtest --strategy xs_momentum --yahoo THYAO.IS GARAN.IS ASELS.IS --rebalance ME
quantlab option --spot 100 --strike 105 --maturity 0.25 --rate 0.40 --vol 0.35
```

Library:

```python
from quantlab import run_backtest, CostModel
from quantlab.data import download_yahoo
from quantlab.strategies import time_series_momentum

prices = download_yahoo(["THYAO.IS", "GARAN.IS", "ASELS.IS"], start="2018-01-01")
res = run_backtest(prices, time_series_momentum(prices, lookback=126), CostModel(), max_gross_leverage=1.5)
print(res.stats["sharpe"], res.stats["max_drawdown"])
```

## Demo output (synthetic data, net of costs)

![equity curves](docs/equity_curves.png)

| Strategy | CAGR | Vol | Sharpe | Max DD | Annual turnover |
|---|---:|---:|---:|---:|---:|
| TS momentum | -0.1% | 5.9% | 0.02 | -17.6% | 11.0x |
| MA crossover | 9.0% | 11.8% | 0.79 | -14.2% | 3.4x |
| XS momentum (12-1) | -2.4% | 10.5% | -0.18 | -27.4% | 3.6x |
| Risk parity | 11.7% | 18.5% | 0.69 | -26.5% | 0.6x |
| Equal weight | 12.0% | 18.6% | 0.70 | -25.0% | 0.1x |

The synthetic market is a correlated random walk with positive drift, so no
timing strategy *should* have an edge here. That makes it a useful sanity check:

* **Costs matter.** Time-series momentum has a gross Sharpe of 0.19; at
  5 bps/side it is ~0.00 and at 25 bps/side it is -0.76. High-turnover signals
  must clear the cost hurdle before they are interesting.
* **In-sample ≠ out-of-sample.** In walk-forward, the parameter chosen on each
  training window had training Sharpe up to 1.7, while the stitched
  out-of-sample Sharpe was -0.19. This is overfitting, measured.

## Correctness checks (tests)

* **No look-ahead:** a "cheating" signal that uses the same day's return earns
  nothing; every strategy produces identical weights whether or not future
  prices are present in the input.
* Buy-and-hold equals the asset's price return exactly.
* Costs equal `turnover × (commission × 1.05 + slippage)`.
* Black-Scholes matches Hull's textbook example; put-call parity holds;
  analytic Greeks match finite differences; implied vol round-trips to 1e-8;
  Monte Carlo is within 3 standard errors.
* Risk parity equalises risk contributions; min-variance beats equal weight.
* Pairs trading recovers the true hedge ratio of a cointegrated pair.

CI runs `ruff` and `pytest` on Python 3.10–3.12.

## Design notes

* **Vectorised, not event-driven.** Daily-bar research is fast in pandas; the
  look-ahead rule is enforced in one place (`weights.shift(1)`) and tested.
* **Costs as a fraction of turnover.** Simple and transparent; slippage is a
  per-side bps assumption you should calibrate to the instrument's spread.
* **High-rate environment.** Option examples use a 40% rate, so rate and
  dividend terms are handled explicitly rather than assumed small.

## Limitations / roadmap

- [ ] Event-driven engine with limit orders and partial fills
- [ ] Survivorship-bias-free BIST universe and corporate actions
- [ ] Engle-Granger / ADF cointegration test for pair selection
- [ ] Volatility surface fitting (SVI) for VIOP options
- [ ] Numba acceleration for the stateful strategies

## License

MIT
