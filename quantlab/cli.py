"""Command line entry point.

Examples
--------
quantlab backtest --strategy tsmom --synthetic
quantlab backtest --strategy xs_momentum --csv data/bist_prices.csv --rebalance ME
quantlab backtest --strategy tsmom --yahoo THYAO.IS ASELS.IS GARAN.IS --start 2018-01-01
quantlab option --spot 100 --strike 105 --maturity 0.25 --rate 0.40 --vol 0.35
"""

from __future__ import annotations

import argparse

from quantlab import strategies as st
from quantlab.backtest import run_backtest
from quantlab.costs import CostModel
from quantlab.data import download_yahoo, load_csv, synthetic_prices
from quantlab.metrics import format_summary
from quantlab.options import Option, greeks, price


def _backtest(args: argparse.Namespace) -> None:
    if args.csv:
        prices = load_csv(args.csv)
    elif args.yahoo:
        prices = download_yahoo(args.yahoo, start=args.start)
    else:
        prices = synthetic_prices(n_assets=8, n_days=1500)
    weights = st.STRATEGIES[args.strategy](prices)
    costs = CostModel(commission_rate=args.commission_bps / 1e4, slippage_bps=args.slippage_bps)
    res = run_backtest(prices, weights, costs, rebalance=args.rebalance)
    print(f"Strategy: {args.strategy} | assets: {prices.shape[1]} | days: {len(prices)}")
    print(format_summary(res.stats))
    if args.out:
        res.equity.to_csv(args.out, header=["equity"])
        print(f"equity curve -> {args.out}")


def _option(args: argparse.Namespace) -> None:
    o = Option(args.spot, args.strike, args.maturity, args.rate, args.vol, args.kind)
    print(f"{args.kind} price: {price(o):.4f}")
    for k, v in greeks(o).items():
        print(f"{k:>6}: {v:.4f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="quantlab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backtest", help="run a strategy backtest")
    b.add_argument("--strategy", choices=list(st.STRATEGIES), default="tsmom")
    src = b.add_mutually_exclusive_group()
    src.add_argument("--csv", help="wide CSV of close prices with a Date column")
    src.add_argument("--yahoo", nargs="+", help="tickers, e.g. THYAO.IS ASELS.IS")
    src.add_argument("--synthetic", action="store_true", help="use generated data (default)")
    b.add_argument("--start", default="2018-01-01")
    b.add_argument("--commission-bps", type=float, default=4.0)
    b.add_argument("--slippage-bps", type=float, default=5.0)
    b.add_argument("--rebalance", choices=["W", "ME", "QE"], default=None)
    b.add_argument("--out", help="write equity curve CSV")
    b.set_defaults(func=_backtest)

    o = sub.add_parser("option", help="price a European option")
    o.add_argument("--spot", type=float, required=True)
    o.add_argument("--strike", type=float, required=True)
    o.add_argument("--maturity", type=float, required=True, help="years")
    o.add_argument("--rate", type=float, default=0.0)
    o.add_argument("--vol", type=float, required=True)
    o.add_argument("--kind", choices=["call", "put"], default="call")
    o.set_defaults(func=_option)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
