"""Are TSMOM exit gaps a turn-of-month effect?

TSMOM rebalances at month-end closes, so with next-open fills every entry and exit
happens on the overnight gap from the last trading day of a month into the first.
If that night is unusually strong for all stocks, exits look 'costly' (you sell after
the gap) without the signal predicting anything. Compare, per stock-night:
  * every month-turn night (unconditional),
  * the nights a TSMOM rule entered, and the nights it exited,
  * ordinary (non-month-turn) nights.
t-statistics are clustered by night (all stocks share the same date).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.rigour import core
from research.rigour.analysis import rules, signals


def clustered_t(df: pd.DataFrame) -> tuple[float, float, int]:
    """Mean of df.gap and its t-stat with clustering by df.day."""
    m = df.gap.mean()
    g = (df.gap - m).groupby(df.day).sum()
    se = np.sqrt((g ** 2).sum()) / len(df)
    return m, m / se if se > 0 else np.nan, g.size


def main() -> None:
    rows = []
    for sym in core.study_symbols():
        df = core.load_ohlc(sym)
        idx = df.index
        o, c = df["open"].to_numpy(), df["close"].to_numpy()
        gap = np.r_[np.nan, np.log(o[1:] / c[:-1])]
        first_of_month = np.r_[False, idx.month[1:] != idx.month[:-1]]
        base = pd.DataFrame(dict(symbol=sym, day=idx, gap=gap, tom=first_of_month)).iloc[1:]
        base["kind"] = np.where(base.tom, "all month-turn nights", "other nights")
        rows.append(base[["symbol", "day", "gap", "kind"]])
        for name, spec in rules():
            if not name.startswith("TSMOM"):
                continue
            run = core.strategy_returns(df, signals(df, spec), "next_open", 0.0, 0.0)
            for side, ts in (("entry", run.entries), ("exit", run.exits)):
                ts = ts[ts > 0]
                rows.append(pd.DataFrame(dict(symbol=sym, day=idx[ts], gap=gap[ts], kind=f"{name} {side}")))
    ev = pd.concat(rows, ignore_index=True)
    out = []
    for kind, g in ev.groupby("kind"):
        m, t, nd = clustered_t(g)
        out.append(dict(kind=kind, n=len(g), nights=nd, mean_gap_pct=100 * m, t_clustered=t,
                        pct_positive=100 * (g.gap > 0).mean()))
    res = pd.DataFrame(out)
    # Exit minus the unconditional month-turn gap on the same nights' stocks:
    tom = ev[ev.kind == "all month-turn nights"].set_index(["symbol", "day"]).gap
    extra = []
    for kind in sorted(k for k in ev.kind.unique() if k.startswith("TSMOM")):
        g = ev[ev.kind == kind]
        # excess of this stock's gap over the cross-sectional mean gap that night
        xs = tom.groupby(level="day").mean()
        d = g.assign(gap=g.gap.to_numpy() - xs.reindex(g.day).to_numpy()).dropna()
        m, t, nd = clustered_t(d)
        extra.append(dict(kind=kind, mean_gap_minus_cross_section_pct=100 * m, t_clustered=t))
    res = res.merge(pd.DataFrame(extra), on="kind", how="left")
    res.to_csv(core.RESEARCH / "output" / "rigour" / "turn_of_month.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
