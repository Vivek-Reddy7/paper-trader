"""Does moving-average trend following on Indian large caps survive honest execution?

A study across today's NIFTY 50 stocks, 2010-2025, using paper-trader's own
engine. Three questions:

  1. Before costs, does an SMA crossover beat buy-and-hold on the same stock?
  2. How much does filling at the signal bar's close (lookahead) inflate results
     compared with filling at the next open?
  3. How much do realistic Indian delivery costs take, and how does that scale
     with turnover?

Run from the repository root:

    PYTHONPATH=src .venv/bin/python research/nifty50_study.py ingest   # fetch once (network)
    PYTHONPATH=src .venv/bin/python research/nifty50_study.py run      # offline, repeatable

Outputs go to research/output/: results.csv (one row per symbol x config),
summary.csv, figures, and RESULTS.md with the numbers a write-up would cite.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
DB = HERE / "data" / "nifty50_adjusted.db"

START, END = date(2010, 1, 1), date(2025, 12, 31)
ELIGIBLE_IF_FIRST_BAR_BY = date(2010, 3, 31)  # full-period stocks only
WINDOWS = [(5, 20), (10, 30), (20, 50), (50, 200)]
FILLS = ["next_open", "same_close"]
# Percent per side. "realistic" approximates Indian equity delivery: STT 0.1% per
# side plus exchange, stamp, GST and discount brokerage, rounded to 0.12%,
# with 0.05% adverse slippage. "stressed" roughly doubles both.
COSTS = {"free": (0.0, 0.0), "realistic": (0.12, 0.05), "stressed": (0.25, 0.10)}
STARTING_CASH = 1_000_000.0
INDEX = "^NSEI"  # NIFTY 50 price index: no survivorship bias, no dividends


def symbols() -> list[str]:
    lines = (HERE / "nifty50_symbols.txt").read_text().splitlines()
    return [s.strip() for s in lines if s.strip() and not s.startswith("#")]


def ingest(refresh: bool) -> None:
    from paper_trader.datasource.yfinance_source import YFinanceSource
    from paper_trader.storage.store import BarStore

    DB.parent.mkdir(parents=True, exist_ok=True)
    store, source = BarStore(DB), YFinanceSource(adjusted=True)
    for yahoo in [f"{s}.NS" for s in symbols()] + [INDEX]:
        if store.count(yahoo) and not refresh:
            print(f"{yahoo:16s} already stored ({store.count(yahoo)} bars)")
            continue
        try:
            bars = source.fetch(yahoo, START, END)
        except Exception as exc:  # network and upstream failures are normal here
            print(f"{yahoo:16s} FAILED: {exc}")
            continue
        n = store.upsert(bars)
        print(f"{yahoo:16s} {n:5d} bars, {source.rejected.get(yahoo, 0)} rows rejected"
              + (f", first {bars[0].day}" if bars else ""))


def exposure(bars, fills) -> float:
    """Share of days a position was held (from the fill log)."""
    from paper_trader.backtest.metrics import exposure_pct

    holding, i, flags = False, 0, []
    fills = sorted(fills, key=lambda f: f.day)
    for b in bars:
        while i < len(fills) and fills[i].day <= b.day:
            holding = fills[i].side == "BUY"
            i += 1
        flags.append(holding)
    return exposure_pct(flags)


def run_symbol(symbol: str) -> list[dict]:
    from paper_trader.backtest import engine, metrics
    from paper_trader.costs import CostModel
    from paper_trader.storage.store import BarStore
    from paper_trader.strategy.sma_crossover import SmaCrossover

    bars = BarStore(DB).load(symbol, START, END)
    qty = int(STARTING_CASH // bars[0].open)
    left = STARTING_CASH - qty * bars[0].open
    bh = metrics.compute([qty * b.close + left for b in bars])
    rows = []
    for fast, slow in WINDOWS:
        for fill in FILLS:
            for cost_name, (comm, slip) in COSTS.items():
                res = engine.run(bars, SmaCrossover(fast, slow), STARTING_CASH,
                                 CostModel(commission_pct=comm, slippage_pct=slip), fill_timing=fill)
                m = metrics.compute([p.value for p in res.equity_curve])
                rows.append(dict(
                    symbol=symbol.removesuffix(".NS"), first_day=bars[0].day.isoformat(), n_bars=len(bars),
                    window=f"{fast}/{slow}", fill=fill, costs=cost_name,
                    cagr=m.cagr_pct, total_return=m.total_return_pct, vol=m.ann_vol_pct, sharpe=m.sharpe,
                    max_dd=m.max_drawdown_pct, trades=res.n_trades, trades_per_year=res.n_trades / m.years,
                    exposure=exposure(bars, res.fills), costs_paid_pct=100 * res.total_commission / STARTING_CASH,
                    bh_cagr=bh.cagr_pct, bh_sharpe=bh.sharpe, bh_max_dd=bh.max_drawdown_pct,
                    excess_cagr=m.cagr_pct - bh.cagr_pct,
                ))
    return rows


def run() -> None:
    import pandas as pd
    from paper_trader.storage.store import BarStore

    store = BarStore(DB)
    universe, excluded = [], []
    for s in symbols():
        y = f"{s}.NS"
        bars = store.load(y, START, END) if store.count(y) else []
        if bars and bars[0].day <= ELIGIBLE_IF_FIRST_BAR_BY:
            universe.append(y)
        else:
            excluded.append((s, bars[0].day.isoformat() if bars else "no data"))
    print(f"{len(universe)} stocks with data from {START} to {END}; {len(excluded)} excluded")

    with ProcessPoolExecutor() as pool:
        rows = [r for chunk in pool.map(run_symbol, universe) for r in chunk]
    OUT.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    idx = pd.DataFrame(run_symbol(INDEX)) if store.count(INDEX) else pd.DataFrame()
    if not idx.empty:
        idx.to_csv(OUT / "index_results.csv", index=False)
    df.to_csv(OUT / "results.csv", index=False)

    keys = ["window", "fill", "costs"]
    summ = df.groupby(keys).agg(
        stocks=("symbol", "count"),
        median_cagr=("cagr", "median"), median_bh_cagr=("bh_cagr", "median"),
        median_excess_cagr=("excess_cagr", "median"),
        pct_beat_bh=("excess_cagr", lambda x: 100 * (x > 0).mean()),
        median_sharpe=("sharpe", "median"), median_bh_sharpe=("bh_sharpe", "median"),
        median_max_dd=("max_dd", "median"), median_bh_max_dd=("bh_max_dd", "median"),
        trades_per_year=("trades_per_year", "mean"), exposure=("exposure", "median"),
    ).reset_index()
    summ.to_csv(OUT / "summary.csv", index=False)

    piv = df.pivot_table(index=["symbol", "window", "costs"], columns="fill", values="cagr").reset_index()
    piv["lookahead_bias"] = piv["same_close"] - piv["next_open"]
    bias = piv[piv.costs == "realistic"].groupby(["window"])["lookahead_bias"].agg(["median", "mean", lambda x: 100 * (x > 0).mean()])
    bias.columns = ["median_pp", "mean_pp", "pct_stocks_inflated"]
    bias.reset_index().to_csv(OUT / "lookahead_bias.csv", index=False)

    honest = df[df.fill == "next_open"]
    dr = honest.pivot_table(index=["symbol", "window"], columns="costs", values="cagr").reset_index()
    dr = dr.merge(honest[honest.costs == "free"][["symbol", "window", "trades_per_year"]], on=["symbol", "window"])
    dr["drag_realistic"] = dr["free"] - dr["realistic"]
    dr["drag_stressed"] = dr["free"] - dr["stressed"]
    drag = dr.groupby("window")[["trades_per_year", "drag_realistic", "drag_stressed"]].median().reset_index()
    drag.to_csv(OUT / "cost_drag.csv", index=False)

    figures(df, piv, dr)
    write_results(df, summ, bias.reset_index(), drag, universe, excluded, idx)
    print(f"wrote {OUT}")


def figures(df, piv, dr) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [f"{f}/{s}" for f, s in WINDOWS]
    h = df[(df.fill == "next_open") & (df.costs == "realistic")]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([h[h.window == w]["excess_cagr"] for w in order], tick_labels=order)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(xlabel="SMA windows (fast/slow)", ylabel="CAGR minus buy-and-hold CAGR (pp)",
           title="Excess annual return vs buy-and-hold, next-open fills, realistic costs")
    fig.tight_layout(); fig.savefig(OUT / "fig1_excess_vs_buy_and_hold.png", dpi=160); plt.close(fig)

    b = piv[piv.costs == "realistic"].groupby("window")["lookahead_bias"].median().reindex(order)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(order, b.values)
    ax.set(xlabel="SMA windows (fast/slow)", ylabel="Median CAGR inflation (pp)",
           title="Lookahead bias: same-bar-close fills vs next-open fills")
    fig.tight_layout(); fig.savefig(OUT / "fig2_lookahead_bias.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for w in order:
        s = dr[dr.window == w]
        ax.scatter(s["trades_per_year"], s["drag_realistic"], s=12, label=w)
    ax.set(xlabel="Trades per year", ylabel="CAGR lost to realistic costs (pp)",
           title="Cost drag scales with turnover")
    ax.legend(title="windows"); fig.tight_layout(); fig.savefig(OUT / "fig3_cost_drag.png", dpi=160); plt.close(fig)


def write_results(df, summ, bias, drag, universe, excluded, idx) -> None:
    def table(frame, digits=2):
        cols = list(frame.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in frame.iterrows():
            lines.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(lines)

    order = {f"{f}/{s}": i for i, (f, s) in enumerate(WINDOWS)}
    def sort(frame):
        return frame.sort_values(by=[c for c in ["window", "costs"] if c in frame.columns],
                                 key=lambda c: c.map(order) if c.name == "window" else c)
    main = sort(summ[(summ.fill == "next_open")].drop(columns=["fill"]))
    bias, drag = sort(bias), sort(drag)
    if not idx.empty:
        ih = idx[idx.fill == "next_open"][["window", "costs", "cagr", "sharpe", "max_dd", "trades_per_year", "exposure", "bh_cagr", "bh_sharpe", "bh_max_dd"]]
        index_md = "## Same strategy on the NIFTY 50 index itself (^NSEI price index, next-open fills)\n" + \
            "The index is a survivorship-free benchmark but excludes dividends (about 1-1.5% a year).\n\n" + table(sort(ih))
    else:
        index_md = ""
    text = f"""# NIFTY 50 SMA-crossover study: results

Generated by `research/nifty50_study.py run`. Every number below comes from `output/*.csv`.

## Setup
- Universe: {len(universe)} of {len(universe) + len(excluded)} current NIFTY 50 stocks with daily data from {START} to {END}
  (split- and dividend-adjusted Yahoo Finance prices). Excluded for shorter history: {", ".join(f"{s} ({d})" for s, d in excluded)}.
- Strategy: long-only SMA crossover, all-in/all-out, windows {", ".join(f"{f}/{s}" for f, s in WINDOWS)}.
- Fills: next bar's open (honest) vs the signal bar's close (lookahead).
- Costs per side: free; realistic 0.12% + 0.05% slippage; stressed 0.25% + 0.10%.
- Benchmark: buy-and-hold of the same stock over the same period, no costs.
- Sharpe uses a zero risk-free rate (Indian T-bill yields were roughly 4-8% over the period, so absolute Sharpe ratios are overstated; comparisons are unaffected).

## Main results (next-open fills)
{table(main)}

## Lookahead bias (same-close minus next-open CAGR, percentage points, realistic costs)
{table(bias)}

## Cost drag by window (median, next-open fills)
{table(drag)}

{index_md}

## Limitations to state in any write-up
1. Survivorship bias: the universe is today's index, i.e. stocks that did well enough to be in it now. This flatters buy-and-hold more than the strategy, but the direction of the net effect should be stated, not assumed.
2. One strategy family and one market; no parameter was chosen using the test period, but four windows were tried, so the best one is optimistic.
3. Costs are approximations of Indian delivery charges, not a broker's exact schedule; taxes on gains are ignored.
4. Yahoo adjusted data; a small number of malformed rows were dropped at ingestion.
"""
    (OUT / "RESULTS.md").write_text(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["ingest", "run"])
    ap.add_argument("--refresh", action="store_true", help="re-download even if stored")
    a = ap.parse_args()
    sys.exit(ingest(a.refresh) if a.command == "ingest" else run())
