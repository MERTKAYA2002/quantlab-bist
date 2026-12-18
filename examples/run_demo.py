"""End-to-end demo: strategies, cost impact, walk-forward, risk parity, options.

Runs offline on synthetic data by default. To use real BIST data:
    python examples/run_demo.py --yahoo THYAO.IS ASELS.IS GARAN.IS AKBNK.IS BIMAS.IS KCHOL.IS EREGL.IS TUPRS.IS
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from quantlab import strategies as st
from quantlab.backtest import run_backtest
from quantlab.costs import CostModel
from quantlab.data import download_yahoo, synthetic_pair, synthetic_prices
from quantlab.metrics import drawdown_series
from quantlab.options import Option, greeks, implied_vol, monte_carlo_price, price
from quantlab.portfolio import rolling_allocation
from quantlab.walkforward import walk_forward

OUT = Path(__file__).resolve().parent.parent / "docs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yahoo", nargs="+")
    ap.add_argument("--start", default="2016-01-01")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    prices = download_yahoo(args.yahoo, args.start) if args.yahoo else synthetic_prices(8, 2000, seed=11)
    costs = CostModel()

    # 1. strategy comparison, net of BIST-style costs
    runs = {
        "TS momentum": run_backtest(prices, st.time_series_momentum(prices), costs, max_gross_leverage=1.5),
        "MA crossover": run_backtest(prices, st.moving_average_crossover(prices), costs),
        "XS momentum (12-1)": run_backtest(prices, st.cross_sectional_momentum(prices), costs, rebalance="ME"),
        "Risk parity": run_backtest(prices, rolling_allocation(prices, "risk_parity"), costs),
        "Equal weight": run_backtest(prices, pd.DataFrame(1 / prices.shape[1], index=prices.index,
                                                          columns=prices.columns), costs, rebalance="ME"),
    }
    table = pd.DataFrame({k: v.stats for k, v in runs.items()}).T
    cols = ["cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "cvar_95", "ann_turnover"]
    print("\n=== Strategy comparison (net of costs) ===")
    print(table[cols].to_string(float_format=lambda x: f"{x:8.3f}"))
    (OUT / "results.md").write_text(table[cols].round(3).to_markdown())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, height_ratios=[3, 1])
    for name, res in runs.items():
        ax1.plot(res.equity, label=name, lw=1.3)
        ax2.plot(drawdown_series(res.returns), lw=0.9)
    ax1.set_title("Equity curves (net of commission + BSMV + slippage)")
    ax1.legend(frameon=False)
    ax1.set_yscale("log")
    ax2.set_title("Drawdown")
    fig.tight_layout()
    fig.savefig(OUT / "equity_curves.png", dpi=130)

    # 2. cost sensitivity
    print("\n=== Cost sensitivity: TS momentum Sharpe ===")
    w = st.time_series_momentum(prices)
    for bps in [0, 5, 10, 25, 50]:
        cm = CostModel(commission_rate=bps / 1e4, slippage_bps=bps)
        print(f"{bps:>3} bps/side -> Sharpe {run_backtest(prices, w, cm).stats['sharpe']:.2f}")

    # 3. walk-forward
    wf = walk_forward(prices, st.time_series_momentum, {"lookback": [21, 63, 126, 252]},
                      train_days=504, test_days=126, costs=costs)
    print(f"\n=== Walk-forward OOS: Sharpe {wf.stats['sharpe']:.2f}, MaxDD {wf.stats['max_drawdown']:.1%} ===")
    print(wf.chosen_params.to_string())

    # 4. pairs trading
    pair = synthetic_pair(1500)
    pr = run_backtest(pair, st.pairs_trading(pair, "Y", "X"), costs)
    print(f"\n=== Pairs trading (synthetic cointegrated pair): Sharpe {pr.stats['sharpe']:.2f} ===")

    # 5. options
    o = Option(spot=100, strike=105, maturity=0.25, rate=0.40, vol=0.35, kind="call")
    p = price(o)
    mc, se = monte_carlo_price(o)
    print("\n=== Option (TRY-like 40% rate) ===")
    print(f"BS price {p:.4f} | MC {mc:.4f} ± {1.96 * se:.4f} | implied vol back-out {implied_vol(p, o):.4f}")
    print({k: round(float(v), 4) for k, v in greeks(o).items()})
    print(f"\nCharts and tables written to {OUT}")


if __name__ == "__main__":
    main()
