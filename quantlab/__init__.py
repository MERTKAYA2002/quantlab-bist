"""QuantLab-BIST: a small, tested research toolkit for systematic trading.

Modules
-------
data        price loading and synthetic market generation
costs       BIST-style transaction cost model (commission, BSMV, slippage)
backtest    vectorised, look-ahead-safe backtester
strategies  signal generators (momentum, mean reversion, pairs, cross-sectional)
metrics     performance and risk statistics (Sharpe, Sortino, drawdown, VaR, CVaR)
portfolio   portfolio construction (min-variance, risk parity, inverse vol)
options     Black-Scholes pricing, Greeks, implied volatility
walkforward walk-forward parameter optimisation
"""

from quantlab.backtest import BacktestResult, run_backtest
from quantlab.costs import CostModel
from quantlab.metrics import summary

__all__ = ["BacktestResult", "CostModel", "run_backtest", "summary"]
__version__ = "0.1.0"
