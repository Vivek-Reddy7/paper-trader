"""Risk and return metrics for an equity curve.

Total return alone hides most of what matters. Two strategies that both
end up 40% can differ completely in how long they took, how far they fell
on the way, and how much of the time they were exposed at all. These are
the standard ones, computed from daily values with no external
dependencies so they can be checked by hand.

Conventions:
  - 252 trading days a year.
  - Sharpe uses a zero risk-free rate. That flatters every strategy
    equally, so comparisons between them stay fair; absolute Sharpe values
    should be read with that in mind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TRADING_DAYS = 252


@dataclass(frozen=True)
class Metrics:
    total_return_pct: float
    cagr_pct: float
    ann_vol_pct: float
    sharpe: float
    max_drawdown_pct: float
    years: float


def daily_returns(values: list[float]) -> list[float]:
    return [values[i] / values[i - 1] - 1.0 for i in range(1, len(values)) if values[i - 1] > 0]


def max_drawdown_pct(values: list[float]) -> float:
    peak, worst = float("-inf"), 0.0
    for v in values:
        peak = max(peak, v)
        if peak > 0:
            worst = min(worst, (v / peak - 1.0) * 100.0)
    return worst


def compute(values: list[float]) -> Metrics:
    """Metrics for a series of daily portfolio values (oldest first)."""
    if len(values) < 2 or values[0] <= 0:
        raise ValueError("need at least two positive daily values")
    years = (len(values) - 1) / TRADING_DAYS
    growth = values[-1] / values[0]
    rets = daily_returns(values)
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1) if len(rets) > 1 else 0.0
    vol = math.sqrt(var) * math.sqrt(TRADING_DAYS)
    sharpe = (mean * TRADING_DAYS) / vol if vol > 0 else 0.0
    cagr = (growth ** (1.0 / years) - 1.0) * 100.0 if years > 0 and growth > 0 else -100.0
    return Metrics(
        total_return_pct=(growth - 1.0) * 100.0,
        cagr_pct=cagr,
        ann_vol_pct=vol * 100.0,
        sharpe=sharpe,
        max_drawdown_pct=max_drawdown_pct(values),
        years=years,
    )


def exposure_pct(in_market: list[bool]) -> float:
    """Share of days holding a position."""
    return 100.0 * sum(in_market) / len(in_market) if in_market else 0.0
