"""Walk-forward optimisation: pick parameters on a training window, trade them
on the following unseen window, roll forward. The stitched out-of-sample
returns are an honest estimate of live performance (unlike a single
in-sample grid search, which overfits)."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from quantlab.backtest import run_backtest
from quantlab.costs import CostModel
from quantlab.metrics import sharpe_ratio, summary


@dataclass
class WalkForwardResult:
    oos_returns: pd.Series
    chosen_params: pd.DataFrame
    stats: dict


def walk_forward(
    prices: pd.DataFrame,
    strategy: Callable[..., pd.DataFrame],
    param_grid: dict[str, list],
    train_days: int = 504,
    test_days: int = 126,
    costs: CostModel | None = None,
    score: Callable[[pd.Series], float] = sharpe_ratio,
) -> WalkForwardResult:
    costs = costs or CostModel()
    keys = list(param_grid)
    combos = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*param_grid.values())]

    oos_chunks, chosen = [], []
    start = train_days
    while start < len(prices):
        end = min(start + test_days, len(prices))
        train = prices.iloc[start - train_days : start]

        best, best_score = None, -float("inf")
        for params in combos:
            res = run_backtest(train, strategy(train, **params), costs)
            s = score(res.returns.iloc[1:])
            if pd.notna(s) and s > best_score:
                best, best_score = params, s
        if best is None:
            best = combos[0]

        # signals need warm-up history, so compute on train+test, keep only test part
        window = prices.iloc[start - train_days : end]
        res = run_backtest(window, strategy(window, **best), costs)
        oos_chunks.append(res.returns.iloc[train_days:])
        chosen.append({"test_start": prices.index[start], **best, "train_score": best_score})
        start = end

    oos = pd.concat(oos_chunks)
    return WalkForwardResult(oos, pd.DataFrame(chosen).set_index("test_start"), summary(oos))
