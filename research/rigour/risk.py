"""Risk-adjusted view of the honest configuration (referee, paper round 1, item 3),
and the beta-matched decomposition alongside the exposure-matched one (item 2).
Reads waterfall_series.csv only."""
import numpy as np
import pandas as pd

from research.rigour import riskfree, stats

OUT = __import__("pathlib").Path(__file__).resolve().parents[1] / "output" / "rigour"


def main() -> None:
    s = pd.read_csv(OUT / "waterfall_series.csv", index_col=0, parse_dates=True)
    rf = riskfree.daily_rf(s.index).fillna(0.0).to_numpy()
    lc = stats.log_cagr
    bh_n, bh_g = s["Buy-and-hold|1111"].to_numpy(), s["Buy-and-hold|1011"].to_numpy()
    rows = []
    for name in dict.fromkeys(c.split("|")[0] for c in s.columns):
        r = s[f"{name}|1111"].to_numpy()
        ex = r - rf
        v = np.cumprod(1 + r)
        dd = (v / np.maximum.accumulate(v) - 1).min()
        down = ex[ex < 0]
        row = dict(rule=name, cagr=100 * (np.exp(lc(r) / 100) - 1) if False else None,
                   log_cagr=lc(r), vol=100 * r.std(ddof=1) * np.sqrt(252),
                   sharpe=ex.mean() / ex.std(ddof=1) * np.sqrt(252),
                   sortino=ex.mean() / np.sqrt((down ** 2).sum() / len(ex)) * np.sqrt(252),
                   max_dd=100 * dd, calmar=lc(r) / abs(100 * dd))
        if name != "Buy-and-hold":
            sd, _, p = stats.sharpe_diff_test(ex, bh_n - rf)
            rg = s[f"{name}|1011"].to_numpy()
            beta = float(np.polyfit(bh_g - rf, rg - rf, 1)[0])
            mix_b = beta * bh_g + (1 - beta) * rf
            row.update(sharpe_diff_vs_bh=sd, lw_p_vs_bh=p, beta=beta,
                       exposure_part_beta=lc(mix_b) - lc(bh_g), timing_beta=lc(rg) - lc(mix_b))
        rows.append(row)
    d = pd.DataFrame(rows).drop(columns="cagr")
    d.to_csv(OUT / "risk_adjusted.csv", index=False)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
