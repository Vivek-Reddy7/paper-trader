"""Sensitivity of the honest configuration (point-in-time universe, next-open fills) to the
cost schedule and the cash rate (paper referee, round 2, S3).

Variants
  baseline        realistic costs, OECD interbank rate
  stressed costs  0.25% (+STT step) + 0.10% slippage per side
  rate - 1pp      interbank rate minus 1 percentage point a year, floored at 0
  rate x 0.5      half the interbank rate
  rate = 0        no interest on cash
  stressed, x0.5  stressed costs and half the interbank rate
  no costs        no trading costs at all (favourable to the rules; paper referee, round 3)
Buy-and-hold gets the same costs (it holds no cash, so the rate barely affects it).
Same bootstrap as waterfall.py (seed, B, block)."""
import json
import numpy as np
import pandas as pd

from research.rigour import core, riskfree, stats, waterfall as wf

OUT = wf.OUT
VARIANTS = [("baseline", "realistic", lambda r: r),
            ("stressed costs", "stressed", lambda r: r),
            ("rate - 1pp", "realistic", lambda r: np.maximum(r - 0.01 / 252, 0.0)),
            ("rate x 0.5", "realistic", lambda r: 0.5 * r),
            ("rate = 0", "realistic", lambda r: 0.0 * r),
            ("stressed, rate x 0.5", "stressed", lambda r: 0.5 * r),
            ("no costs", "free", lambda r: r)]


def main() -> None:
    from research.rigour.analysis import rules
    UU = wf._universes()
    U = UU["pit"]
    # same calendar as waterfall.py: union over both universes, so the baseline reproduces it
    cal = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for u in UU.values() for df, _ in u.values()])))
    cal = cal[(cal >= wf.WINDOW_START) & (cal <= wf.WINDOW_END)]
    specs = [("Buy-and-hold", ("bh", None, None))] + list(rules())
    rf0 = {y: riskfree.daily_rf(df.index).fillna(0.0).to_numpy() for y, (df, _) in U.items()}
    port = {}
    for name, spec in specs:
        pos = {y: wf.level_positions(df, spec) for y, (df, _) in U.items()}
        for vname, cname, rate in VARIANTS:
            ser = {}
            for y, (df, active) in U.items():
                cm, sl = core.costs_for(cname, df.index)
                r, m, _ = wf.sleeve_returns(df, pos[y], active, "next_open", cm, sl, rate(rf0[y]))
                ser[y] = (r, m, df.index)
            port[(name, vname)] = wf.portfolio(ser, cal)
    rng = np.random.default_rng(wf.SEED)
    idx = stats.stationary_bootstrap_indices(len(cal), wf.B, wf.BLOCK, rng)
    lc = stats.log_cagr
    ppy = len(cal) / ((cal[-1] - cal[0]).days / 365.25)          # observed trading days a year
    lcc = lambda x: (np.exp(ppy * np.log1p(x).mean()) - 1.0) * 100.0  # calendar-time CAGR
    rows = []
    for vname, _, _ in VARIANTS:
        bh = port[("Buy-and-hold", vname)]
        for name, _ in specs[1:]:
            r = port[(name, vname)]
            b = np.array([lc(r[i]) - lc(bh[i]) for i in idx])
            rows.append(dict(variant=vname, rule=name, excess=lc(r) - lc(bh), lo=np.quantile(b, .025),
                             hi=np.quantile(b, .975), rule_cagr=lc(r), bh_cagr=lc(bh),
                             excess_calendar=lcc(r) - lcc(bh), bh_cagr_calendar=lcc(bh)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "sensitivity.csv", index=False)
    base = d[d.variant == "baseline"].set_index("rule").excess
    d["change_vs_baseline"] = d.apply(lambda x: x.excess - base[x.rule], axis=1)
    d.to_csv(OUT / "sensitivity.csv", index=False)
    (OUT / "sensitivity_meta.json").write_text(json.dumps(dict(days=len(cal), window=[str(cal[0].date()), str(cal[-1].date())]), indent=1))
    pd.set_option("display.width", 200)
    print(d.round(2).to_string(index=False))
    print(len(cal))


if __name__ == "__main__":
    main()
