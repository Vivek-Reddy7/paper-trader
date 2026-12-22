"""Survivorship: today's NIFTY 50 constituents vs the point-in-time membership.

Input: research/data/external/nifty50_changes.csv with columns
    effective_date, removed, added, source
(NSE symbols as of the change; the facts file INDIA_FACTS.md documents each row).
Membership is rebuilt backwards from today's constituent list: walking back
through each change, the added stock leaves and the removed stock rejoins.

Portfolios (equal weight across the members on each day, rebalanced daily):
  * BH: each member's buy-and-hold daily return.
  * Rule: each member's strategy daily return (rule run on that stock's full
    history; only days of membership count).
Survivorship bias = metric on today's constituents minus metric on the
point-in-time universe, for BH and for rule-minus-BH. Members without usable
price data are reported as a coverage gap, not silently dropped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from research.rigour import core

CHANGES = core.RESEARCH / "data" / "external" / "nifty50_changes.csv"
PIT_DB = core.RESEARCH / "data" / "nifty50_pit_adjusted.db"
ALIASES = core.RESEARCH / "data" / "external" / "symbol_aliases.csv"  # old_symbol,yahoo_symbol (renames)


def today_members() -> list[str]:
    lines = (core.RESEARCH / "nifty50_symbols.txt").read_text().splitlines()
    return [s.strip() for s in lines if s.strip() and not s.startswith("#")]


# Same company under an older symbol -> its current symbol (identity for membership).
CANONICAL = {"SESAGOA": "VEDL", "SSLT": "VEDL", "MCDOWELL-N": "UNITDSPR", "INFRATEL": "INDUSTOWER",
             "IBULHSGFIN": "SAMMAANCAP", "ZOMATO": "ETERNAL", "TATAMOTORS": "TMPV"}
# Demerger placeholders held for days or weeks; not tradable members for this study.
PLACEHOLDERS = {"DUMMYITC", "ITCHOTELS", "DUMMYTATAM", "TMCV"}


def _canon(x) -> str | None:
    x = "" if pd.isna(x) else str(x).strip()
    if not x or x in PLACEHOLDERS:
        return None
    return CANONICAL.get(x, x)


def membership(start=pd.Timestamp(core.START), end=pd.Timestamp(core.END)) -> pd.DataFrame:
    """Rows of (symbol, start, end) membership spells inside [start, end], symbols canonical."""
    ch = pd.read_csv(CHANGES, parse_dates=["effective_date"]).sort_values("effective_date", ascending=False)
    ch = ch[(ch.effective_date > start) & (ch.effective_date <= end)]
    current = {_canon(s): end for s in today_members()}   # symbol -> spell end
    spells = []
    for _, r in ch.iterrows():
        d = r.effective_date
        add, rem = _canon(r.added), _canon(r.removed)
        if add is not None and add in current:
            spells.append((add, d, current.pop(add)))      # member from d onward
        if rem is not None:
            current[rem] = d - pd.Timedelta(days=1)        # member until the day before
    for s, e in current.items():
        spells.append((s, start, e))
    return pd.DataFrame(spells, columns=["symbol", "start", "end"])


def member_counts(spells: pd.DataFrame) -> pd.Series:
    cal = pd.bdate_range(core.START, core.END)
    return pd.Series([int(((spells.start <= d) & (spells.end >= d)).sum()) for d in cal], index=cal)


def ingest(symbols: list[str]) -> pd.DataFrame:
    """Fetch adjusted daily bars for symbols not already stored (network; Yahoo)."""
    from paper_trader.datasource.yfinance_source import YFinanceSource
    from paper_trader.storage.store import BarStore
    store, src = BarStore(PIT_DB), YFinanceSource(adjusted=True)
    alias = {}
    if ALIASES.exists():
        a = pd.read_csv(ALIASES); alias = dict(zip(a.old_symbol, a.yahoo_symbol))
    rows = []
    for s in symbols:
        y = alias.get(s, f"{s}.NS")
        if store.count(y):
            rows.append(dict(symbol=s, yahoo=y, bars=store.count(y), status="stored")); continue
        try:
            bars = src.fetch(y, core.START, core.END)
            n = store.upsert(bars)
            rows.append(dict(symbol=s, yahoo=y, bars=n, status="ok" if n else "empty",
                             first=bars[0].day if bars else None, last=bars[-1].day if bars else None))
        except Exception as exc:  # delisted or renamed tickers fail here; recorded as coverage gaps
            rows.append(dict(symbol=s, yahoo=y, bars=0, status=f"failed: {str(exc)[:60]}"))
    return pd.DataFrame(rows)


def _load_any(yahoo: str) -> pd.DataFrame | None:
    from paper_trader.storage.store import BarStore
    for db in (core.DB, PIT_DB):
        if Path(db).exists() and BarStore(db).count(yahoo):
            return core.load_ohlc(yahoo, db)
    return None


def analyse() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Equal-weight member portfolios: today's constituents vs point-in-time."""
    from research.rigour.analysis import rules, signals
    cm, sl = core.COSTS["realistic"]
    spells = membership()
    alias = {}
    if ALIASES.exists():
        a = pd.read_csv(ALIASES); alias = dict(zip(a.old_symbol, a.yahoo_symbol))
    cal = core.load_ohlc("^NSEI").index
    cal = cal[cal >= pd.Timestamp(core.START)]
    coverage = []
    bh_cols, rule_cols = {}, {name: {} for name, _ in rules()}
    member_mask = {}
    for sym in sorted(spells.symbol.unique()):
        y = alias.get(sym, f"{sym}.NS")
        df = None if y == "NONE" else _load_any(y)
        sp = spells[spells.symbol == sym]
        days_member = sum(((cal >= r.start) & (cal <= r.end)).sum() for r in sp.itertuples())
        if df is None or len(df) < 260:
            coverage.append(dict(symbol=sym, yahoo=y, member_days=int(days_member), covered_days=0, status="no data"))
            continue
        m = np.zeros(len(cal), dtype=bool)
        for r in sp.itertuples():
            m |= np.asarray((cal >= r.start) & (cal <= r.end) & cal.isin(df.index))
        member_mask[sym] = m
        coverage.append(dict(symbol=sym, yahoo=y, member_days=int(days_member), covered_days=int(m.sum()),
                             status="ok", first_bar=df.index[0].date()))
        bh_cols[sym] = pd.Series(core.buy_and_hold_returns(df), index=df.index).reindex(cal)
        for name, spec in rules():
            run = core.strategy_returns(df, signals(df, spec), "next_open", *core.costs_for("realistic", df.index))
            rule_cols[name][sym] = pd.Series(run.returns, index=df.index).reindex(cal)
    cov = pd.DataFrame(coverage)
    M = pd.DataFrame(member_mask, index=cal)
    today = [s for s in today_members() if s in M.columns]
    BH = pd.DataFrame(bh_cols)
    # A stock's first day in the panel (or first day of membership) carries its day-0 return; drop it.
    def port(R, cols, mask):
        Rm = R[cols].where(mask[cols]).iloc[1:]
        return Rm.mean(axis=1, skipna=True).fillna(0.0)
    full = pd.DataFrame(True, index=cal, columns=today)
    for s in today:  # today's-constituents universe: whole period, but only once the stock has data
        full[s] = BH[s].notna()
    rows = []
    bh_pit, bh_today = port(BH, list(M.columns), M), port(BH, today, full)
    series = {"BH pit": bh_pit, "BH today": bh_today}
    for name, _ in rules():
        R = pd.DataFrame(rule_cols[name])
        r_pit, r_today = port(R, list(M.columns), M), port(R, today, full)
        series[f"{name} pit"], series[f"{name} today"] = r_pit, r_today
        rows.append(dict(rule=name,
                         bh_cagr_today=core.cagr(bh_today.to_numpy()), bh_cagr_pit=core.cagr(bh_pit.to_numpy()),
                         rule_cagr_today=core.cagr(r_today.to_numpy()), rule_cagr_pit=core.cagr(r_pit.to_numpy()),
                         ))
    res = pd.DataFrame(rows)
    res["excess_today"] = res.rule_cagr_today - res.bh_cagr_today
    res["excess_pit"] = res.rule_cagr_pit - res.bh_cagr_pit
    res["bh_survivorship_bias"] = res.bh_cagr_today - res.bh_cagr_pit
    res["excess_survivorship_bias"] = res.excess_today - res.excess_pit
    # Also: equal-weight member count over time and the index itself for reference
    counts = M.sum(axis=1)
    idx = core.load_ohlc("^NSEI"); idx_cagr = core.cagr(core.buy_and_hold_returns(idx))
    meta = pd.DataFrame([dict(members_min=int(counts.min()), members_median=float(counts.median()),
                              members_max=int(counts.max()), index_price_cagr=idx_cagr,
                              n_spells=len(spells), n_symbols=spells.symbol.nunique(),
                              coverage_member_days_pct=100 * cov.covered_days.sum() / cov.member_days.sum())])
    pd.DataFrame(series).to_csv(core.RESEARCH / "output" / "rigour" / "survivorship_series.csv")
    return res, cov, meta


def inference(B: int = 1000, block: int = 20, seed: int = 20261223) -> pd.DataFrame:
    """HAC, Ledoit-Wolf and stationary-bootstrap CIs on the survivorship portfolios."""
    from research.rigour import stats
    from research.rigour.analysis import rules
    S = pd.read_csv(core.RESEARCH / "output" / "rigour" / "survivorship_series.csv", index_col=0, parse_dates=True)
    idx = stats.stationary_bootstrap_indices(len(S), B, block, np.random.default_rng(seed))
    lc = stats.log_cagr
    def ci(f):
        bb = np.array([f(i) for i in idx]); return np.quantile(bb, .025), np.quantile(bb, .975)
    rows = []
    for name, _ in rules():
        for u in ("pit", "today"):
            r, b = S[f"{name} {u}"].to_numpy(), S[f"BH {u}"].to_numpy()
            t, _ = stats.hac_mean_test(r - b); sd, _, pz = stats.sharpe_diff_test(r, b)
            lo, hi = ci(lambda i: lc(r[i]) - lc(b[i]))
            rows.append(dict(rule=name, universe=u, excess=lc(r) - lc(b), lo=lo, hi=hi, hac_t=t, sharpe_diff=sd, lw_p=pz))
        r1, b1, r2, b2 = (S[k].to_numpy() for k in (f"{name} today", "BH today", f"{name} pit", "BH pit"))
        f = lambda i: (lc(r1[i]) - lc(b1[i])) - (lc(r2[i]) - lc(b2[i]))
        lo, hi = ci(f)
        rows.append(dict(rule=name, universe="bias(today-pit)", excess=f(slice(None)), lo=lo, hi=hi))
    b1, b2 = S["BH today"].to_numpy(), S["BH pit"].to_numpy()
    lo, hi = ci(lambda i: lc(b1[i]) - lc(b2[i]))
    rows.append(dict(rule="BH", universe="bias(today-pit)", excess=lc(b1) - lc(b2), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def main() -> None:
    out = core.RESEARCH / "output" / "rigour"
    res, cov, meta = analyse()
    res.to_csv(out / "survivorship.csv", index=False)
    cov.to_csv(out / "survivorship_coverage.csv", index=False)
    meta.to_csv(out / "survivorship_meta.csv", index=False)
    inf = inference(); inf.to_csv(out / "survivorship_inference.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(2).to_string(index=False)); print(meta.round(2).to_string(index=False))
    print(inf.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
