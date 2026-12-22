"""Check the point-in-time buy-and-hold against the official NSE total-return indices.

Inputs: research/output/rigour/waterfall_series.csv (from waterfall.py) and
research/data/external/nifty50_tri_monthly.csv, month-end closes of the NIFTY 50 TRI
and NIFTY 50 Equal Weight TRI, Nov 2011-Dec 2025, from niftyindices.com
(Reports > Historical Data > Total Return Index). The index file is not
redistributed (NSE Indices terms); download it from that page.

Output: research/output/rigour/tri_check.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.rigour import core

OUT = core.RESEARCH / "output" / "rigour"
TRI = core.RESEARCH / "data" / "external" / "nifty50_tri_monthly.csv"
SERIES = {"Buy-and-hold|1111": "B&H honest (PIT, net costs, next-open)",
          "Buy-and-hold|0001": "B&H PIT, gross, same-close",
          "Buy-and-hold|0000": "B&H today's constituents, gross, same-close"}


def monthly() -> pd.DataFrame:
    s = pd.read_csv(OUT / "waterfall_series.csv", index_col=0, parse_dates=True)
    m = {lab: (1 + s[c]).groupby(s.index.to_period("M")).prod() - 1 for c, lab in SERIES.items()}
    t = pd.read_csv(TRI, parse_dates=["date"]).pivot(index="date", columns="index", values="tri")
    t.index = t.index.to_period("M")
    for c in t:
        m["Official " + c] = t[c].pct_change()
    return pd.DataFrame(m).dropna()


def main() -> None:
    M = monthly()
    cagr = (1 + M).prod() ** (12 / len(M)) - 1
    rows = []
    for lab in SERIES.values():
        for b in [c for c in M if c.startswith("Official")]:
            d = M[lab] - M[b]
            rows.append(dict(series=lab, benchmark=b, months=len(M),
                             cagr=100 * cagr[lab], bench_cagr=100 * cagr[b],
                             diff_pp=100 * (cagr[lab] - cagr[b]), corr=M[lab].corr(M[b]),
                             tracking_error=100 * d.std() * np.sqrt(12)))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "tri_check.csv", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
