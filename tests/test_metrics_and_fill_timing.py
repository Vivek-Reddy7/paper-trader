"""Risk metrics and the same-close fill mode used to measure lookahead bias."""

from datetime import date, timedelta

import pytest

from paper_trader.backtest import engine, metrics
from paper_trader.datasource.base import Bar
from paper_trader.strategy.base import Signal, Strategy
from paper_trader.strategy.sma_crossover import SmaCrossover


def bars_from(opens_closes):
    start = date(2026, 1, 5)
    out = []
    for i, (o, c) in enumerate(opens_closes):
        out.append(Bar("TEST", start + timedelta(days=i), o, max(o, c), min(o, c), c, 1000))
    return out


class BuyOnSecondBar(Strategy):
    name = "buy_second"

    def on_bar(self, history):
        return Signal.BUY if len(history) == 2 else Signal.HOLD


def test_same_close_fills_at_signal_bar_close():
    bars = bars_from([(10, 10), (10, 20), (30, 30)])
    res = engine.run(bars, BuyOnSecondBar(), starting_cash=100.0, fill_timing="same_close")
    assert res.fills[0].day == bars[1].day
    assert res.fills[0].price == 20


def test_next_open_is_default_and_fills_a_bar_later():
    bars = bars_from([(10, 10), (10, 20), (30, 30)])
    res = engine.run(bars, BuyOnSecondBar(), starting_cash=100.0)
    assert res.fills[0].day == bars[2].day
    assert res.fills[0].price == 30


def test_unknown_fill_timing_rejected():
    with pytest.raises(ValueError):
        engine.run(bars_from([(10, 10)]), BuyOnSecondBar(), fill_timing="tomorrow_close")


def test_metrics_on_known_curve():
    # Doubles over exactly one trading year, with one 50% drawdown on the way.
    values = [100.0] * 126 + [50.0] + [200.0] * 126
    m = metrics.compute(values)
    assert m.years == pytest.approx(1.0)
    assert m.total_return_pct == pytest.approx(100.0)
    assert m.cagr_pct == pytest.approx(100.0)
    assert m.max_drawdown_pct == pytest.approx(-50.0)


def test_flat_curve_has_zero_vol_and_sharpe():
    m = metrics.compute([100.0, 100.0, 100.0])
    assert m.ann_vol_pct == 0.0 and m.sharpe == 0.0


def test_exposure():
    assert metrics.exposure_pct([True, False, True, True]) == 75.0


def test_sma_signals_unchanged_by_windowed_history():
    # The crossover now reads only the last slow+1 closes; signals on a long
    # series must match what a full-history computation gives.
    closes = [100 + 10 * ((i // 15) % 2) + (i % 7) for i in range(300)]
    bars = bars_from([(c, c) for c in closes])
    s = SmaCrossover(5, 20)

    def full_history_signal(history):
        cl = [b.close for b in history]
        if len(cl) < 21:
            return Signal.HOLD
        f, sl = sum(cl[-5:]) / 5, sum(cl[-20:]) / 20
        fp, sp = sum(cl[-6:-1]) / 5, sum(cl[-21:-1]) / 20
        if fp <= sp and f > sl:
            return Signal.BUY
        if fp >= sp and f < sl:
            return Signal.SELL
        return Signal.HOLD

    for i in range(1, len(bars) + 1):
        assert s.on_bar(bars[:i]) == full_history_signal(bars[:i])
