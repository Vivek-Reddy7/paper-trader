"""Check the vectorised backtests against the engine's results.csv."""
from __future__ import annotations

import pandas as pd

from research.rigour import core

def main() -> None:
    ref = pd.read_csv(core.RESEARCH / "output" / "results.csv")
    rows = []
    for sym in sorted(ref.symbol.unique()):
        df = core.load_ohlc(f"{sym}.NS", clean=False)
        bh = core.cagr(core.buy_and_hold_returns(df))
        for (fast, slow) in core.WINDOWS:
            sig = core.sma_cross_signals(df["close"].to_numpy(), fast, slow)
            for fill in ("next_open", "same_close"):
                for cname, (cm, sl) in core.COSTS.items():
                    run = core.strategy_returns(df, sig, fill, cm, sl)
                    r = ref[(ref.symbol == sym) & (ref.window == f"{fast}/{slow}") & (ref.fill == fill) & (ref.costs == cname)].iloc[0]
                    rows.append(dict(symbol=sym, window=f"{fast}/{slow}", fill=fill, costs=cname,
                                     d_cagr=core.cagr(run.returns) - r.cagr, d_bh=bh - r.bh_cagr,
                                     d_trades=len(run.entries) + len(run.exits) - r.trades))
    d = pd.DataFrame(rows)
    out = core.RESEARCH / "output" / "rigour"; out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "validation.csv", index=False)
    print("configs:", len(d))
    print("abs CAGR diff pp: median %.4f  p95 %.4f  max %.4f" % (d.d_cagr.abs().median(), d.d_cagr.abs().quantile(.95), d.d_cagr.abs().max()))
    print("abs BH CAGR diff pp max %.4f" % d.d_bh.abs().max())
    print("trade-count mismatches:", int((d.d_trades != 0).sum()))
    print(d.groupby(["fill","costs"]).d_cagr.agg(lambda x: x.abs().max()).round(4).to_string())

if __name__ == "__main__":
    main()
