"""Run the tax and risk-free analyses. PYTHONPATH=src:. .venv/bin/python -m research.rigour.run_tax_rf"""
import json
import pandas as pd
from research.rigour import core, taxes, riskfree
OUT = core.RESEARCH / "output" / "rigour"
syms = core.study_symbols()
t = pd.concat([taxes.run_all(syms, 1_000_000.0), taxes.run_all(syms, 10_000_000.0)])
t.to_csv(OUT / "after_tax.csv", index=False)
ts = t   # one equal-weight book per rule and capital level: already a summary
ts.to_csv(OUT / "after_tax_summary.csv", index=False)
d, spa = riskfree.run(syms)
d.to_csv(OUT / "riskfree.csv", index=False)
rs = d.groupby("rule").agg(median_sharpe_rf0=("sharpe_rf0", "median"), median_sharpe_excess=("sharpe_excess", "median"),
    median_bh_sharpe_excess=("bh_sharpe_excess", "median"), median_excess_with_interest=("excess_with_interest", "median"),
    pct_beat_with_interest=("excess_with_interest", lambda x: 100 * (x > 0).mean()),
    pct_sig_pos=("hac_t_with_interest", lambda x: 100 * (x > 1.96).mean()),
    pct_sig_neg=("hac_t_with_interest", lambda x: 100 * (x < -1.96).mean()), median_exposure=("exposure", "median"),
    pct_lw_sharpe_better=("lw_p_excess", lambda x: 0.0),  # placeholder, replaced below
    ).reset_index()
g = d.assign(better=(d.lw_p_excess < 0.05) & (d.sharpe_diff_excess > 0), worse=(d.lw_p_excess < 0.05) & (d.sharpe_diff_excess < 0))
lw = g.groupby("rule").agg(pct_lw_sharpe_better=("better", lambda x: 100 * x.mean()), pct_lw_sharpe_worse=("worse", lambda x: 100 * x.mean()))
rs = rs.drop(columns="pct_lw_sharpe_better").merge(lw.reset_index(), on="rule")
rs.to_csv(OUT / "riskfree_summary.csv", index=False)
(OUT / "riskfree_spa.json").write_text(json.dumps(spa, indent=1, default=float))
pd.set_option("display.width", 220)
print(ts.round(2).to_string(index=False)); print(rs.round(2).to_string(index=False)); print(spa)
tw = pd.concat([taxes.run_window(syms, 1_000_000.0), taxes.run_window(syms, 10_000_000.0)])
tw.to_csv(OUT / "after_tax_window.csv", index=False)
print(tw.round(2).to_string(index=False))
