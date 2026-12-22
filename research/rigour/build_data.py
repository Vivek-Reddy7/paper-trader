"""Rebuild the local price data the study needs (network; Yahoo Finance).

Raw Yahoo prices are not redistributed with this repository, so run this once before
the analysis modules:

    PYTHONPATH=src:. python -m research.rigour.build_data

1. today's NIFTY 50 constituents  -> research/data/nifty50_adjusted.db
2. every point-in-time member      -> research/data/nifty50_pit_adjusted.db
3. dividend amounts (today's list) -> research/data/external/dividends.csv

Steps 1 and 2 skip symbols already stored. Yahoo revises history, so a rebuild can
differ slightly from the data behind the published numbers (SHA-256s of the original
databases are listed in research/rigour/README.md)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from research.rigour import core, survivorship as sv


def fetch_dividends(symbols, out: Path) -> pd.DataFrame:
    """Ex-date dividend amounts with the unadjusted previous close (for yields)."""
    import yfinance as yf
    rows = []
    for y in symbols:
        h = yf.Ticker(y).history(start=core.START, end=core.END, auto_adjust=False, actions=True)
        if h.empty or "Dividends" not in h:
            continue
        h.index = h.index.tz_localize(None).normalize()
        prev = h["Close"].shift(1)
        for day, amt in h.loc[h["Dividends"] > 0, "Dividends"].items():
            pc = prev.loc[day]
            rows.append(dict(symbol=y, ex_date=day.date(), dividend=float(amt),
                             prev_close_unadj=float(pc), yield_pct=100 * float(amt) / float(pc)))
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dividends-only", action="store_true")
    ap.add_argument("--dividends-out", type=Path, default=core.RESEARCH / "data" / "external" / "dividends.csv")
    ap.add_argument("--symbols", nargs="*", help="limit the dividend fetch to these Yahoo symbols")
    a = ap.parse_args()
    if not a.dividends_only:
        from research import nifty50_study
        nifty50_study.ingest(refresh=False)
        rep = sv.ingest(sorted(sv.membership().symbol.unique()))
        rep.to_csv(core.RESEARCH / "output" / "rigour" / "pit_ingest_report.csv", index=False)
        print(rep.status.value_counts().to_string())
    d = fetch_dividends(a.symbols or core.study_symbols(), a.dividends_out)
    print(f"{len(d)} dividends for {d.symbol.nunique() if len(d) else 0} symbols -> {a.dividends_out}")


if __name__ == "__main__":
    main()
