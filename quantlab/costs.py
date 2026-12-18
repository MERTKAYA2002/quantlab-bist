"""Transaction cost model.

Turkish brokerage commissions are charged on traded notional and BSMV
(banking and insurance transaction tax, 5%) is charged on the commission itself.
Slippage models the spread / market impact paid on every trade.
All rates are fractions of traded notional (1 bp = 0.0001).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class CostModel:
    commission_rate: float = 0.0004   # 4 bps per side
    bsmv_rate: float = 0.05           # 5% tax on commission
    slippage_bps: float = 5.0         # half-spread + impact, per side

    @property
    def rate_per_turnover(self) -> float:
        """Total cost as a fraction of traded notional."""
        return self.commission_rate * (1 + self.bsmv_rate) + self.slippage_bps / 10_000

    def cost(self, turnover: pd.Series | float) -> pd.Series | float:
        """Cost (fraction of equity) given turnover (sum of |weight changes|)."""
        return turnover * self.rate_per_turnover

    @classmethod
    def zero(cls) -> CostModel:
        return cls(commission_rate=0.0, bsmv_rate=0.0, slippage_bps=0.0)
