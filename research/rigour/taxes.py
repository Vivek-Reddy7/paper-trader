"""After-tax comparison of the rules with buy-and-hold, for one Indian resident individual.

Design (revised after the referee report, M8):
  * One investor holds an equal-weight book: capital is split equally across the stocks
    at the start, and each stock's sleeve runs the rule (or buy-and-hold) on its own.
    Capital gains from all sleeves go into ONE tax book per financial year, so set-off
    is portfolio-wide and the annual LTCG exemption is granted once, not once per stock.
  * Buy-and-hold pays the same costs as the rules on its single round trip.
  * Costs are the dated "realistic" preset (core.costs_for), STT included in commission.

Statute (INDIA_FACTS.md section 3; Finance Act memoranda 2018 and 2024):
  STCG (s.111A): 15% to 22 Jul 2024, 20% from 23 Jul 2024.
  LTCG: exempt under s.10(38) for transfers before 1 Apr 2018 (and its losses cannot be
    set off); s.112A from 1 Apr 2018: 10% above Rs 1,00,000 a year, cost grandfathered
    to the highest price quoted on 31 Jan 2018 for shares bought on or before that date;
    12.5% above Rs 1,25,000 for transfers from 23 Jul 2024.
  Long term = held for more than 12 months.
  Cess on tax: 3% to FY2017-18, 4% (health and education cess) from FY2018-19.
  Surcharge is not modelled (it depends on total income; capped at 15% on these gains).
  Set-off: short-term losses against short- or long-term gains; long-term losses only
    against long-term gains; unabsorbed losses carried forward 8 assessment years.
  STT is not deductible in computing gains (s.48).
  Dividends: from FY2020-21 taxable at the slab rate (parameter DIVIDEND_RATE, default
    30% + cess); before that, dividend distribution tax was paid by the company, so the
    total-return price already nets it out. Dividend yields come from Yahoo's actual
    dividend amounts over the unadjusted previous close (data/external/dividends.csv).
  Tax is settled on the first trading day of each new financial year from the sleeves'
    cash pro rata; any shortfall is met by selling positions pro rata at that day's open,
    and those forced sales are themselves costed and taxed.
Both books are liquidated at the last close and taxed, so the comparison is wealth in hand.
Interest on idle cash (run_window only) is credited at the risk-free rate on days a sleeve is
fully in cash and taxed as slab-rate income (INTEREST_RATE).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.rigour import core

GRANDFATHER_DAY = pd.Timestamp("2018-01-31")
CHANGE_2024 = pd.Timestamp("2024-07-23")
LTCG_START = pd.Timestamp("2018-04-01")
DIVIDEND_TAX_START = pd.Timestamp("2020-04-01")
STT = 0.10            # percent per side, inside the commission; not deductible
DIVIDEND_RATE = 0.30  # slab rate assumed for dividends from FY2020-21
INTEREST_RATE = 0.30  # slab rate assumed for interest on idle cash
DIVIDENDS = core.RESEARCH / "data" / "external" / "dividends.csv"


def fy_of(d: pd.Timestamp) -> int:
    return d.year if d.month >= 4 else d.year - 1


def cess(fy: int) -> float:
    return 1.04 if fy >= 2018 else 1.03


def stcg_rate(d):
    return 0.20 if d >= CHANGE_2024 else 0.15


def ltcg_rate(d):
    if d < LTCG_START:
        return 0.0
    return 0.125 if d >= CHANGE_2024 else 0.10


def ltcg_exemption(fy: int) -> float:
    return 125_000.0 if fy >= 2024 else 100_000.0


def is_long_term(buy_day: pd.Timestamp, sell_day: pd.Timestamp) -> bool:
    return sell_day > buy_day + pd.DateOffset(months=12)


class TaxBook:
    """Per-FY capital-gains book for one taxpayer, with set-off and 8-year carry-forward."""

    def __init__(self):
        self.st, self.lt = {}, {}               # FY -> {rate: net gain}
        self.other = {}                         # FY -> tax on other income (dividends), before cess
        self.carry_st, self.carry_lt = [], []   # [[fy, amount]]

    def add(self, fy, kind, rate, amount):
        if kind == "lt" and rate == 0.0:
            return  # pre-Apr-2018 LTCG: exempt, and its losses cannot be set off
        book = self.st if kind == "st" else self.lt
        book.setdefault(fy, {}).setdefault(rate, 0.0)
        book[fy][rate] += amount

    def add_other_tax(self, fy, tax):
        self.other[fy] = self.other.get(fy, 0.0) + tax

    @staticmethod
    def _wrate(items):
        pos = {k: v for k, v in items.items() if v > 0}
        tot = sum(pos.values())
        return sum(k * v for k, v in pos.items()) / tot if tot > 0 else 0.0

    def settle(self, fy) -> float:
        st, lt = self.st.pop(fy, {}), self.lt.pop(fy, {})
        self.carry_st = [x for x in self.carry_st if fy - x[0] <= 8 and x[1] > 0]
        self.carry_lt = [x for x in self.carry_lt if fy - x[0] <= 8 and x[1] > 0]
        st_net, lt_net = sum(st.values()), sum(lt.values())
        if st_net < 0 and lt_net > 0:
            use = min(-st_net, lt_net); st_net += use; lt_net -= use
        for x in self.carry_st:
            for which in ("st", "lt"):
                net = st_net if which == "st" else lt_net
                if net > 0 and x[1] > 0:
                    use = min(x[1], net); x[1] -= use
                    if which == "st":
                        st_net -= use
                    else:
                        lt_net -= use
        for x in self.carry_lt:
            if lt_net > 0 and x[1] > 0:
                use = min(x[1], lt_net); x[1] -= use; lt_net -= use
        tax = self.other.pop(fy, 0.0)
        if st_net < 0:
            self.carry_st.append([fy, -st_net])
        else:
            tax += st_net * self._wrate(st)
        if lt_net < 0:
            self.carry_lt.append([fy, -lt_net])
        elif lt_net > 0:
            tax += max(lt_net - ltcg_exemption(fy), 0.0) * self._wrate(lt)
        return tax * cess(fy)


def dividend_yields(symbol: str, index: pd.DatetimeIndex) -> np.ndarray:
    """Dividend yield (fraction of the previous close) on each ex-date, 0 elsewhere."""
    y = np.zeros(len(index))
    if not DIVIDENDS.exists():
        return y
    d = pd.read_csv(DIVIDENDS, parse_dates=["ex_date"])
    d = d[d.symbol == symbol]
    pos = index.get_indexer(d.ex_date)
    ok = pos > 0
    y[pos[ok]] = (d.yield_pct.to_numpy() / 100.0)[ok]
    return y


class Sleeve:
    """One stock's share of the book: long all-in or cash, fills at the open."""

    def __init__(self, symbol, df, buys, sells, cm, sl, capital):
        self.symbol, self.df = symbol, df
        self.o, self.c = df["open"].to_numpy(), df["close"].to_numpy()
        self.pos = {d: i for i, d in enumerate(df.index)}
        self.cm = np.broadcast_to(np.asarray(cm, dtype=float) / 100.0, (len(df),))
        self.sl = sl / 100.0
        self.events = {}
        for t in buys:
            self.events.setdefault(t, []).append("B")
        for t in sells:
            self.events.setdefault(t, []).append("S")
        self.div = dividend_yields(symbol, df.index)
        self.gf = float(df["high"].asof(GRANDFATHER_DAY)) if df.index[0] <= GRANDFATHER_DAY else np.nan
        self.cash, self.shares, self.basis, self.buy_day = capital, 0.0, 0.0, None
        self.rf = None   # daily risk-free return on idle cash, if interest is modelled

    def value(self, t_close: int | None) -> float:
        if t_close is None or self.shares == 0:
            return self.cash
        return self.cash + self.shares * self.c[t_close]

    def _realise(self, book, t, frac, quote):
        """Sell frac of the position at quote (before slippage) and book the gain."""
        day = self.df.index[t]
        n = self.shares * frac
        px = quote * (1 - self.sl)
        proceeds = n * px * (1 - self.cm[t])
        stt_paid = n * px * STT / 100.0
        base_part = self.basis * frac
        cost = base_part
        if self.buy_day <= GRANDFATHER_DAY and day >= LTCG_START and np.isfinite(self.gf):
            cost = max(cost, min(n * self.gf, proceeds + stt_paid))
        gain = proceeds + stt_paid - cost   # STT not deductible: add it back
        if is_long_term(self.buy_day, day):
            book.add(fy_of(day), "lt", ltcg_rate(day), gain)
        else:
            book.add(fy_of(day), "st", stcg_rate(day), gain)
        self.cash += proceeds
        self.shares -= n
        self.basis -= base_part
        if self.shares <= 1e-12:
            self.shares, self.basis, self.buy_day = 0.0, 0.0, None

    def step(self, book, t):
        day = self.df.index[t]
        if self.shares > 0 and self.div[t] > 0:
            amount = self.div[t] * self.shares * self.c[t - 1]
            # total-return prices reinvest the dividend: that reinvestment is a purchase at cost,
            # so it raises the basis (otherwise the dividend is taxed again inside the capital gain)
            self.basis += amount
            if day >= DIVIDEND_TAX_START:
                book.add_other_tax(fy_of(day), DIVIDEND_RATE * amount)
        if self.rf is not None and self.shares == 0 and self.cash > 0 and t > 0:
            interest = self.cash * self.rf[t]
            self.cash += interest
            book.add_other_tax(fy_of(day), INTEREST_RATE * interest)   # interest is slab-rate income
        for side in self.events.get(t, []):
            if side == "B" and self.shares == 0 and self.cash > 0:
                px = self.o[t] * (1 + self.sl)
                self.shares = self.cash / (px * (1 + self.cm[t]))
                # cost of acquisition includes brokerage/charges but not STT
                self.basis = self.shares * px * (1 + self.cm[t] - STT / 100.0)
                self.cash = 0.0
                self.buy_day = day
            elif side == "S" and self.shares > 0:
                self._realise(book, t, 1.0, self.o[t])


def simulate_book(frames: dict, trades: dict, capital: float, cost_preset: str = "realistic") -> float:
    """Post-tax final wealth of an equal-weight book; trades[sym] = (buy_days, sell_days) as indices."""
    sleeves = []
    for s, df in frames.items():
        cm, sl = core.costs_for(cost_preset, df.index)
        b, x = trades[s]
        sleeves.append(Sleeve(s, df, b, x, cm, sl, capital / len(frames)))
    cal = sorted(set().union(*[set(df.index) for df in frames.values()]))
    book = TaxBook()
    last_fy = fy_of(cal[0])
    for day in cal:
        fy = fy_of(day)
        if fy != last_fy:
            tax = book.settle(last_fy)
            if tax > 0:
                _pay(sleeves, book, day, tax)
            last_fy = fy
        for sv in sleeves:
            t = sv.pos.get(day)
            if t is not None:
                sv.step(book, t)
    for sv in sleeves:   # liquidate at each stock's last close
        if sv.shares > 0:
            t = len(sv.c) - 1
            sv._realise(book, t, 1.0, sv.c[t] / (1 - sv.sl))
    tax = book.settle(last_fy)
    return sum(sv.cash for sv in sleeves) - tax


def _pay(sleeves, book, day, tax):
    """Pay tax from cash pro rata; meet any shortfall by pro-rata sales at today's open."""
    cash = sum(sv.cash for sv in sleeves)
    if cash >= tax:
        for sv in sleeves:
            sv.cash -= tax * sv.cash / cash
        return
    for sv in sleeves:
        sv.cash = 0.0
    need = tax - cash
    held = [(sv, sv.pos[day]) for sv in sleeves if sv.shares > 0 and day in sv.pos]
    val = sum(sv.shares * sv.o[t] for sv, t in held)
    if val <= 0:
        return
    frac = min(need / val, 1.0)
    for sv, t in held:
        before = sv.cash
        sv._realise(book, t, frac, sv.o[t])
        sv.cash = before   # proceeds go to the tax office, not back to the sleeve


def run_all(symbols, capital: float = 1_000_000.0) -> pd.DataFrame:
    """Pre- and post-tax CAGR of each rule's equal-weight book and of buy-and-hold."""
    from research.rigour.analysis import rules, signals
    frames = {s: core.load_ohlc(s) for s in symbols}
    years = (max(df.index[-1] for df in frames.values()) - min(df.index[0] for df in frames.values())).days / 365.25
    g = lambda w: ((w / capital) ** (1 / years) - 1) * 100

    def pre_tax(trades):
        tot = 0.0
        for s, df in frames.items():
            cm, sl = core.costs_for("realistic", df.index)
            b, x = trades[s]
            r = core.strategy_returns(df, _signals_from_fills(len(df), b, x), "next_open", cm, sl).returns
            tot += capital / len(frames) * np.prod(1 + r)
        return tot

    bh_trades = {s: ([1], []) for s in frames}   # buy at the open of day 1 (signal on day 0)
    rows = [dict(rule="Buy-and-hold", capital=capital, pre_tax_cagr=g(pre_tax(bh_trades)),
                 post_tax_cagr=g(simulate_book(frames, bh_trades, capital)))]
    for name, spec in rules():
        trades = {}
        for s, df in frames.items():
            cm, sl = core.costs_for("realistic", df.index)
            run = core.strategy_returns(df, signals(df, spec), "next_open", cm, sl)
            trades[s] = (list(run.entries), list(run.exits))
        rows.append(dict(rule=name, capital=capital, pre_tax_cagr=g(pre_tax(trades)),
                         post_tax_cagr=g(simulate_book(frames, trades, capital))))
    d = pd.DataFrame(rows)
    d["tax_drag"] = d.pre_tax_cagr - d.post_tax_cagr
    bh = d.iloc[0]
    d["excess_pre"] = d.pre_tax_cagr - bh.pre_tax_cagr
    d["excess_post"] = d.post_tax_cagr - bh.post_tax_cagr
    return d


def _signals_from_fills(n, buys, sells):
    """Signals one bar before each next-open fill, to replay given fills in strategy_returns."""
    sig = np.zeros(n, dtype=int)
    for t in buys:
        sig[t - 1] = 1
    for t in sells:
        sig[t - 1] = -1
    return sig


def run_window(symbols, capital: float = 1_000_000.0) -> pd.DataFrame:
    """Taxes on the waterfall's honest configuration (today's list): same window, level-state
    positions, next-open fills, dated costs, cash interest credited and taxed.
    The book is not rebalanced (each sleeve keeps its own capital), unlike the waterfall's
    daily-rebalanced portfolio; pre-tax CAGR is reported from the same book so the tax step
    is measured like for like."""
    from research.rigour import riskfree, waterfall
    from research.rigour.analysis import rules
    W0, W1 = waterfall.WINDOW_START, waterfall.WINDOW_END
    frames = {s: core.load_ohlc(s).loc[:W1] for s in symbols}
    years = (W1 - W0).days / 365.25
    g = lambda w: ((w / capital) ** (1 / years) - 1) * 100

    def fills(df, spec):
        p = waterfall.level_positions(df, spec)
        active = np.asarray(df.index >= W0)
        act_next = np.r_[active[1:], False]
        q = np.where(act_next, p, 0)
        q_prev = np.r_[0, q[:-1]]
        q_prev2 = np.r_[0, 0, q[:-2]]
        buys = list(np.where((q_prev2 == 0) & (q_prev == 1))[0])
        sells = list(np.where((q_prev2 == 1) & (q_prev == 0))[0])
        return buys, sells

    def book(spec, taxed):
        sleeves, start = [], []
        for s, df in frames.items():
            cm, sl = core.costs_for("realistic", df.index)
            b, x = fills(df, spec)
            sv = Sleeve(s, df, b, x, cm, sl, capital / len(frames))
            sv.rf = riskfree.daily_rf(df.index).fillna(0.0).to_numpy() * np.asarray(df.index >= W0)
            sleeves.append(sv)
        cal = sorted(set().union(*[set(df.index[df.index >= W0 - pd.Timedelta(days=7)]) for df in frames.values()]))
        tb = TaxBook()
        last_fy = fy_of(cal[0])
        for day in cal:
            fy = fy_of(day)
            if fy != last_fy:
                tax = tb.settle(last_fy)
                if taxed and tax > 0:
                    _pay(sleeves, tb, day, tax)
                last_fy = fy
            for sv in sleeves:
                t = sv.pos.get(day)
                if t is not None:
                    sv.step(tb, t)
        for sv in sleeves:
            if sv.shares > 0:
                t = len(sv.c) - 1
                sv._realise(tb, t, 1.0, sv.c[t] / (1 - sv.sl))
        tax = tb.settle(last_fy)
        return sum(sv.cash for sv in sleeves) - (tax if taxed else 0.0)

    rows = []
    for name, spec in [("Buy-and-hold", ("bh", None, None))] + list(rules()):
        pre, post = book(spec, False), book(spec, True)
        rows.append(dict(rule=name, capital=capital, pre_tax_cagr=g(pre), post_tax_cagr=g(post)))
    d = pd.DataFrame(rows)
    d["tax_drag"] = d.pre_tax_cagr - d.post_tax_cagr
    d["excess_pre"] = d.pre_tax_cagr - d.pre_tax_cagr.iloc[0]
    d["excess_post"] = d.post_tax_cagr - d.post_tax_cagr.iloc[0]
    return d
