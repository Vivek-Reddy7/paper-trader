"""Vectorised daily-return backtests for the rigour study.

The event-driven engine in paper_trader.backtest is the reference
implementation. Bootstraps need thousands of resamples of daily return
series, so this module re-implements the same rules on numpy arrays and is
validated against the engine's results.csv (see validate.py).

Conventions, matching the engine:
  * Signals use the close of day t.
  * next_open: the trade fills at day t+1's open. same_close: at day t's close.
  * SMA crossover enters only on a crossing bar (not merely while fast > slow).
  * Costs per side: slippage moves the fill price against us; commission is
    charged on notional. Both are percentages.
Differences from the engine, stated: fractional shares (the engine buys whole
shares and keeps a cash residue), so CAGRs differ by a few basis points.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
DB = RESEARCH / "data" / "nifty50_adjusted.db"
START, END = date(2010, 1, 1), date(2025, 12, 31)
TRADING_DAYS = 252
WINDOWS = [(5, 20), (10, 30), (20, 50), (50, 200)]
TSMOM_MONTHS = [1, 3, 6, 12]
COSTS = {"free": (0.0, 0.0), "realistic": (0.12, 0.05), "stressed": (0.25, 0.10)}
# STT on delivery trades was 0.125% each side until 30 Jun 2012 (Finance Act 2012 cut the
# buy-side rate to 0.1%): about 0.135% per side of statutory charges before Jul 2012.
STT_CUT = pd.Timestamp("2012-07-01")


def dated_commission(index: pd.DatetimeIndex, before: float = 0.135, after: float = 0.12) -> np.ndarray:
    """Per-bar commission (% per side) with the higher pre-Jul-2012 statutory charges."""
    return np.where(index < STT_CUT, before, after)


def costs_for(cname: str, index: pd.DatetimeIndex):
    """(commission, slippage) for a preset, with the pre-Jul-2012 STT step on non-free presets."""
    cm, sl = COSTS[cname]
    if cm == 0:
        return cm, sl
    return dated_commission(index, cm + 0.015, cm), sl


CORPORATE_ACTIONS = RESEARCH / "data" / "external" / "corporate_actions.csv"
CLEAN_LOG: list[dict] = []   # every correction applied by clean_ohlc, for the data appendix


def load_ohlc(symbol: str, db: Path = DB, clean: bool = True) -> pd.DataFrame:
    """Daily OHLC as a DataFrame indexed by date; cleaned unless clean=False (see clean_ohlc)."""
    from paper_trader.storage.store import BarStore

    bars = BarStore(db).load(symbol, START, END)
    df = pd.DataFrame(
        {"open": [b.open for b in bars], "high": [b.high for b in bars],
         "low": [b.low for b in bars], "close": [b.close for b in bars]},
        index=pd.DatetimeIndex([pd.Timestamp(b.day) for b in bars], name="day"),
    )
    if clean and symbol != "^NSEI":
        df = clean_ohlc(symbol, df, load_ohlc("^NSEI", DB, clean=False))
    return df


def clean_ohlc(symbol: str, df: pd.DataFrame, mkt: pd.DataFrame) -> pd.DataFrame:
    """Repair three documented classes of Yahoo error (corrections logged in CLEAN_LOG).

    1. Leading flat bars (O=H=L=C, repeated) before real trading starts are dropped.
    2. Demergers Yahoo did not adjust (data/external/corporate_actions.csv): all bars
       before the ex-date are scaled by f = (C_ex / C_prev) / (1 + r_NIFTY,ex), i.e. the
       ex-day return is set to the index's return that day. A corrupt ex-day open (outside
       0.8x-1.25x the close) is replaced by the previous adjusted close times the index's gap.
    3. Corrupt opens: |overnight gap| > 11% while |close-to-close| < 6%, the open sits at
       the day's low or high, the price moves back >10% intraday, and the index's own
       overnight gap that day is under 3% (so market-wide crash opens are left alone). The open is replaced by the previous close times the index's
       overnight gap that day, clipped to [low, high]. Real circuit-limit gaps move the close
       too and are not touched.
    """
    df = df.copy()
    o, h, l, c = (df[k].to_numpy(dtype=float).copy() for k in ("open", "high", "low", "close"))
    flat = (o == h) & (h == l) & (l == c)
    lead = 0
    while lead + 1 < len(c) and flat[lead] and c[lead] == c[lead + 1]:
        lead += 1
    if lead:
        CLEAN_LOG.append(dict(symbol=symbol, day=df.index[0].date(), kind="leading flat bars dropped", detail=f"{lead + 1 if flat[lead] else lead} bars"))
        keep = lead + 1 if flat[lead] else lead
        df = df.iloc[keep:].copy()
        o, h, l, c = o[keep:], h[keep:], l[keep:], c[keep:]
    mc = mkt["close"].reindex(df.index).ffill().to_numpy()
    mo = mkt["open"].reindex(df.index).ffill().to_numpy()
    if CORPORATE_ACTIONS.exists():
        ca = pd.read_csv(CORPORATE_ACTIONS, parse_dates=["ex_date"])
        for r in ca[ca.yahoo_symbol == symbol].itertuples():
            if r.ex_date not in df.index:
                continue
            t = df.index.get_loc(r.ex_date)
            f = (c[t] / c[t - 1]) / (mc[t] / mc[t - 1])
            o[:t] *= f; h[:t] *= f; l[:t] *= f; c[:t] *= f
            if not (0.8 * c[t] <= o[t] <= 1.25 * c[t]):
                o[t] = c[t - 1] * mo[t] / mc[t - 1]
                h[t] = max(o[t], c[t], min(h[t], 1.25 * max(o[t], c[t])))
                l[t] = min(o[t], c[t], l[t])
            CLEAN_LOG.append(dict(symbol=symbol, day=r.ex_date.date(), kind=f"{r.kind} adjustment", detail=f"factor {f:.4f}"))
    gap = np.r_[0.0, np.log(o[1:] / c[:-1])]
    cc = np.r_[0.0, np.log(c[1:] / c[:-1])]
    at_edge = (np.abs(o - l) <= 1e-3 * o) | (np.abs(o - h) <= 1e-3 * o)
    intra = np.log(c / o)
    mgap = np.r_[0.0, np.log(mo[1:] / mc[:-1])]
    # isolated bad print: the price snaps back >10% within the day on a day the index opened calmly
    bad = (np.abs(gap) > 0.11) & (np.abs(cc) < 0.06) & at_edge & (np.abs(intra) > 0.10) & (np.abs(mgap) < 0.03)
    bad[0] = False
    for t in np.where(bad)[0]:
        new = float(np.clip(c[t - 1] * mo[t] / mc[t - 1], l[t], h[t]))
        CLEAN_LOG.append(dict(symbol=symbol, day=df.index[t].date(), kind="corrupt open replaced",
                              detail=f"{o[t]:.2f} -> {new:.2f} (prev close {c[t - 1]:.2f})"))
        o[t] = new
    df["open"], df["high"], df["low"], df["close"] = o, h, l, c
    return df


# ---------------------------------------------------------------- signals
def sma_cross_signals(close: np.ndarray, fast: int, slow: int) -> np.ndarray:
    """+1 on an up-cross bar, -1 on a down-cross bar, 0 otherwise (engine rule)."""
    c = pd.Series(close)
    f, s = c.rolling(fast).mean().to_numpy(), c.rolling(slow).mean().to_numpy()
    sig = np.zeros(len(close), dtype=int)
    fp, sp = np.roll(f, 1), np.roll(s, 1)
    ok = ~(np.isnan(f) | np.isnan(s) | np.isnan(fp) | np.isnan(sp))
    ok[0] = False
    sig[ok & (fp <= sp) & (f > s)] = 1
    sig[ok & (fp >= sp) & (f < s)] = -1
    return sig


def tsmom_signals(index: pd.DatetimeIndex, close: np.ndarray, months: int) -> np.ndarray:
    """Long/cash time-series momentum (Moskowitz, Ooi & Pedersen 2012, long-only).

    On the last trading day of each month: if the trailing `months`-month
    return (close to close) is positive, the target is long, otherwise cash.
    Emitted as +1/-1 change signals so the same fill logic applies.
    """
    s = pd.Series(close, index=index)
    month_end = s.groupby([index.year, index.month]).tail(1)
    past = month_end.shift(months)
    target = (month_end / past - 1.0 > 0).astype(float).where(past.notna())
    sig = np.zeros(len(close), dtype=int)
    state = 0
    pos = {d: i for i, d in enumerate(index)}
    for d, t in target.items():
        if np.isnan(t):
            continue
        t = int(t)
        if t != state:
            sig[pos[d]] = 1 if t == 1 else -1
            state = t
    return sig


def positions_from_signals(sig: np.ndarray) -> np.ndarray:
    """Holding state after each bar's signal (1 long, 0 cash). Starts in cash."""
    pos = np.zeros(len(sig), dtype=int)
    state = 0
    for i, x in enumerate(sig):
        if x == 1:
            state = 1
        elif x == -1:
            state = 0
        pos[i] = state
    return pos


# ---------------------------------------------------------------- returns
@dataclass
class Run:
    returns: np.ndarray      # daily simple returns of the portfolio, len = n bars (first = 0 or day-1 effect)
    held: np.ndarray         # 1 if a position was held at that day's close
    entries: np.ndarray      # indices of fill days for buys
    exits: np.ndarray        # indices of fill days for sells
    overnight: np.ndarray    # log return earned close(t-1) -> open(t) while exposed
    intraday: np.ndarray     # log return earned open(t) -> close(t) while exposed


def strategy_returns(df: pd.DataFrame, sig: np.ndarray, fill: str, commission, slippage: float) -> Run:
    """Daily returns of an all-in/all-out long/cash strategy, start fully in cash.

    commission: % per side, a scalar or a per-bar array (see dated_commission).
    """
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    n = len(c)
    cms = np.broadcast_to(np.asarray(commission, dtype=float) / 100.0, (n,))
    sl = slippage / 100.0
    ret = np.zeros(n)
    held = np.zeros(n, dtype=int)
    on = np.zeros(n)
    intra = np.zeros(n)
    entries, exits = [], []
    pending = 0
    state = 0
    for t in range(n):
        cm = cms[t]
        g = 1.0  # gross factor for the day
        if (pending == 1 and state == 1) or (pending == -1 and state == 0):
            pending = 0  # a redundant signal (already in that state) is dropped
        if fill == "next_open" and pending != 0:
            if pending == 1 and state == 0:
                # cash until the open, then shares bought at o*(1+sl) with commission
                g = (c[t] / (o[t] * (1 + sl))) / (1 + cm)
                intra[t] = np.log(c[t] / o[t])
                state = 1
                entries.append(t)
            elif pending == -1 and state == 1:
                # held overnight, sold at the open
                g = (o[t] * (1 - sl) / c[t - 1]) * (1 - cm)
                on[t] = np.log(o[t] / c[t - 1])
                state = 0
                exits.append(t)
            pending = 0
        elif state == 1:
            g = c[t] / c[t - 1]
            on[t] = np.log(o[t] / c[t - 1])
            intra[t] = np.log(c[t] / o[t])
        x = sig[t]
        if fill == "same_close":
            if x == 1 and state == 0:
                g *= (1.0 / (1 + sl)) / (1 + cm)   # buy at close: pay slippage and commission
                state = 1
                entries.append(t)
            elif x == -1 and state == 1:
                g *= (1 - sl) * (1 - cm)
                state = 0
                exits.append(t)
        elif x != 0:
            pending = x
        held[t] = state
        ret[t] = g - 1.0
    return Run(ret, held, np.array(entries), np.array(exits), on, intra)


def buy_and_hold_returns(df: pd.DataFrame) -> np.ndarray:
    """Bought at the first open, no costs (engine convention)."""
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    r = np.empty(len(c))
    r[0] = c[0] / o[0] - 1.0
    r[1:] = c[1:] / c[:-1] - 1.0
    return r


# ---------------------------------------------------------------- metrics
def cagr(r: np.ndarray, days_from_first: bool = True) -> float:
    """Engine convention: years = (n-1)/252 and growth from the first close value."""
    w = np.cumprod(1.0 + r)
    years = (len(r) - 1) / TRADING_DAYS
    growth = w[-1] / w[0]
    return (growth ** (1.0 / years) - 1.0) * 100.0 if growth > 0 else -100.0


def sharpe(r: np.ndarray, rf_daily: np.ndarray | None = None) -> float:
    x = r[1:] if rf_daily is None else r[1:] - rf_daily[1:]
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def max_dd(r: np.ndarray) -> float:
    w = np.cumprod(1.0 + r)
    return float((w / np.maximum.accumulate(w) - 1.0).min() * 100.0)


def study_symbols(min_first: str = "2010-01-31") -> list[str]:
    """Today's constituents (nifty50_symbols.txt) with a full price history from the sample start."""
    from paper_trader.storage.store import BarStore
    store = BarStore(DB)
    lines = (RESEARCH / "nifty50_symbols.txt").read_text().splitlines()
    out = []
    for s in (l.strip() for l in lines if l.strip() and not l.startswith("#")):
        y = f"{s}.NS"
        if store.count(y) and load_ohlc(y).index[0] <= pd.Timestamp(min_first):
            out.append(y)
    return out
