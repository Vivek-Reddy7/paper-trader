"""Inference, data-snooping tests, fill-bias mechanism and a TSMOM baseline.

Run from the repository root:
    PYTHONPATH=src:. .venv/bin/python -m research.rigour.analysis
Writes research/output/rigour/*.csv and analysis_summary.json. Seeded; offline.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from research.rigour import core, stats

OUT = core.RESEARCH / "output" / "rigour"
SEED = 20261221
B = 1000
BLOCKS = [5, 20, 60]
MAIN_BLOCK = 20


def rules():
    for f, s in core.WINDOWS:
        yield f"SMA {f}/{s}", ("sma", f, s)
    for m in core.TSMOM_MONTHS:
        yield f"TSMOM {m}m", ("tsmom", m, None)


def signals(df: pd.DataFrame, spec) -> np.ndarray:
    kind, a, b = spec
    c = df["close"].to_numpy()
    return core.sma_cross_signals(c, a, b) if kind == "sma" else core.tsmom_signals(df.index, c, a)


def build(symbols: list[str]):
    """Daily return panels keyed by (rule, fill, costs), aligned on common dates."""
    frames = {s: core.load_ohlc(s) for s in symbols}
    common = None
    for df in frames.values():
        common = df.index if common is None else common.intersection(df.index)
    bh = {}
    panels: dict[tuple, dict[str, pd.Series]] = {}
    events = []  # entry/exit gaps for the mechanism analysis
    for sym, df in frames.items():
        bh[sym] = pd.Series(core.buy_and_hold_returns(df), index=df.index)
        o, c = df["open"].to_numpy(), df["close"].to_numpy()
        for name, spec in rules():
            sig = signals(df, spec)
            for fill in ("next_open", "same_close"):
                for cname in core.COSTS:
                    cm, sl = core.costs_for(cname, df.index)
                    run = core.strategy_returns(df, sig, fill, cm, sl)
                    panels.setdefault((name, fill, cname), {})[sym] = pd.Series(run.returns, index=df.index)
                    if fill == "next_open" and cname == "free":
                        for t in run.entries:
                            events.append(dict(symbol=sym, rule=name, side="entry", day=df.index[t],
                                               gap=math.log(o[t] / c[t - 1])))
                        for t in run.exits:
                            events.append(dict(symbol=sym, rule=name, side="exit", day=df.index[t],
                                               gap=math.log(o[t] / c[t - 1])))
                        held = run.held.astype(bool)
                        prev_held = np.roll(held, 1); prev_held[0] = False
                        # exposure split: overnight earned when held at prior close; intraday when held at close and bought before today
                        on = np.log(o[1:] / c[:-1])
                        intra = np.log(c / o)
                        events.append(dict(symbol=sym, rule=name, side="decomp", day=None,
                                           strat_overnight=float(on[prev_held[1:]].sum()),
                                           # held at today's close => exposed open->close (entry days bought at the open)
                                           strat_intraday=float(intra[held].sum()),
                                           bh_overnight=float(on.sum()), bh_intraday=float(intra.sum()),
                                           years=(len(c) - 1) / 252))
    return frames, common, bh, panels, pd.DataFrame(events)


def per_config_table(bh, panels) -> pd.DataFrame:
    rows = []
    for (rule, fill, cname), d in panels.items():
        for sym, r in d.items():
            rb = bh[sym].to_numpy(); rs = r.to_numpy()
            t, p = stats.hac_mean_test(rs[1:] - rb[1:])
            sd, z, pz = stats.sharpe_diff_test(rs[1:], rb[1:])
            rows.append(dict(symbol=sym.removesuffix(".NS"), rule=rule, fill=fill, costs=cname,
                             cagr=core.cagr(rs), bh_cagr=core.cagr(rb), excess_cagr=core.cagr(rs) - core.cagr(rb),
                             sharpe=core.sharpe(rs), bh_sharpe=core.sharpe(rb), sharpe_diff=sd,
                             max_dd=core.max_dd(rs), bh_max_dd=core.max_dd(rb),
                             hac_t=t, hac_p=p, lw_z=z, lw_p=pz))
    return pd.DataFrame(rows)


def bootstrap_summary(common, bh, panels, mean_block: int, rng) -> pd.DataFrame:
    """Cross-sectional medians with CIs; dates resampled jointly across stocks."""
    syms = list(bh)
    RB = np.column_stack([bh[s].reindex(common).to_numpy() for s in syms])[1:]
    T = RB.shape[0]
    idx = stats.stationary_bootstrap_indices(T, B, mean_block, rng)
    rows = []
    for (rule, fill, cname), d in panels.items():
        RS = np.column_stack([d[s].reindex(common).to_numpy() for s in syms])[1:]
        ex = stats.log_cagr(RS) - stats.log_cagr(RB)
        med, beat = np.median(ex), 100 * (ex > 0).mean()
        bmed, bbeat = np.empty(B), np.empty(B)
        for b in range(B):
            e = stats.log_cagr(RS[idx[b]]) - stats.log_cagr(RB[idx[b]])
            bmed[b], bbeat[b] = np.median(e), 100 * (e > 0).mean()
        rows.append(dict(rule=rule, fill=fill, costs=cname, block=mean_block,
                         median_excess=med, median_excess_lo=np.quantile(bmed, .025), median_excess_hi=np.quantile(bmed, .975),
                         pct_beat=beat, pct_beat_lo=np.quantile(bbeat, .025), pct_beat_hi=np.quantile(bbeat, .975)))
    return pd.DataFrame(rows)


def fill_bias_bootstrap(common, panels, rng) -> pd.DataFrame:
    syms = list(next(iter(panels.values())))
    T = len(common) - 1
    idx = stats.stationary_bootstrap_indices(T, B, MAIN_BLOCK, rng)
    rows = []
    for rule, *_ in [(r,) for r, _ in rules()]:
        A = np.column_stack([panels[(rule, "same_close", "realistic")][s].reindex(common).to_numpy() for s in syms])[1:]
        N = np.column_stack([panels[(rule, "next_open", "realistic")][s].reindex(common).to_numpy() for s in syms])[1:]
        bias = stats.log_cagr(A) - stats.log_cagr(N)
        bb = np.array([np.median(stats.log_cagr(A[i]) - stats.log_cagr(N[i])) for i in idx])
        rows.append(dict(rule=rule, median_bias_pp=np.median(bias), lo=np.quantile(bb, .025), hi=np.quantile(bb, .975),
                         pct_inflated=100 * (bias > 0).mean()))
    return pd.DataFrame(rows)


def gap_mechanism(events: pd.DataFrame) -> pd.DataFrame:
    ev = events[events.side.isin(["entry", "exit"])]
    rows = []
    for (rule, side), g in ev.groupby(["rule", "side"]):
        x = g.gap.to_numpy() * 100
        # day-clustered SE: average gaps within a day first (events on the same day are correlated)
        daily = g.groupby("day").gap.mean().to_numpy() * 100
        se = daily.std(ddof=1) / math.sqrt(len(daily))
        rows.append(dict(rule=rule, side=side, n_events=len(x), n_days=len(daily), mean_gap_pct=x.mean(),
                         clustered_t=daily.mean() / se if se > 0 else float("nan"), pct_positive=100 * (x > 0).mean()))
    return pd.DataFrame(rows)


def decomposition(events: pd.DataFrame) -> pd.DataFrame:
    d = events[events.side == "decomp"].copy()
    for col in ["strat_overnight", "strat_intraday", "bh_overnight", "bh_intraday"]:
        d[col] = 100 * d[col] / d["years"]
    return d.groupby("rule")[["strat_overnight", "strat_intraday", "bh_overnight", "bh_intraday"]].median().reset_index()


def snooping(common, bh, panels, rng) -> dict:
    """Family = every (stock, rule) at next-open fills and realistic costs, vs that stock's buy-and-hold."""
    syms = list(bh)
    RB = np.column_stack([bh[s].reindex(common).to_numpy() for s in syms])[1:]
    T = RB.shape[0]
    cols, names, SR = [], [], []
    for rule, _ in rules():
        d = panels[(rule, "next_open", "realistic")]
        for j, s in enumerate(syms):
            r = d[s].reindex(common).to_numpy()[1:]
            cols.append(r - RB[:, j]); names.append((s, rule))
            SR.append(r.mean() / r.std(ddof=1))
    D = np.column_stack(cols)
    out = {}
    for L in BLOCKS:
        idx = stats.stationary_bootstrap_indices(T, B, L, rng)
        out[f"block_{L}"] = stats.spa_reality_check(D, idx)
    # Deflated Sharpe of the best strategy series (absolute Sharpe), K = all trials
    SR = np.array(SR); k = int(np.argmax(SR))
    best = D[:, k] + RB[:, syms.index(names[k][0])]
    sk = float(pd.Series(best).skew()); ku = float(pd.Series(best).kurt() + 3)
    out["dsr_best_strategy"] = dict(stock=names[k][0], rule=names[k][1], **stats.deflated_sharpe(SR[k], SR, T, sk, ku))
    # The question is beating buy-and-hold, so also deflate the best information ratio (mean/sd of D)
    IR = D.mean(axis=0) / D.std(axis=0, ddof=1); kr = int(np.argmax(IR))
    sk_r = float(pd.Series(D[:, kr]).skew()); ku_r = float(pd.Series(D[:, kr]).kurt() + 3)
    out["dsr_best_vs_bh"] = dict(stock=names[kr][0], rule=names[kr][1], **stats.deflated_sharpe(IR[kr], IR, T, sk_r, ku_r))
    out["pbo_vs_bh"] = stats.pbo_cscv(D, S=16)
    # Out-of-sample persistence: best rule per stock in 2010-2017, evaluated in 2018-2025
    cut = int(np.searchsorted(common[1:], pd.Timestamp("2018-01-01")))
    rows = []
    for j, s in enumerate(syms):
        k_s = [i for i, n in enumerate(names) if n[0] == s]
        is_m = D[:cut, k_s].mean(axis=0); oos_m = D[cut:, k_s].mean(axis=0)
        b = int(np.argmax(is_m))
        rows.append(dict(symbol=s, best_is_rule=names[k_s[b]][1], is_excess=is_m[b] * 252 * 100,
                         oos_excess_of_is_best=oos_m[b] * 252 * 100, oos_excess_median_rule=float(np.median(oos_m)) * 252 * 100,
                         oos_rank_of_is_best=int((oos_m > oos_m[b]).sum()) + 1, n_rules=len(k_s)))
    pers = pd.DataFrame(rows)
    pers.to_csv(OUT / "oos_persistence.csv", index=False)
    is_all = D[:cut].mean(axis=0); oos_all = D[cut:].mean(axis=0)
    out["oos_persistence"] = dict(
        median_is_best_excess_pct=float(pers.is_excess.median()),
        median_oos_excess_of_is_best_pct=float(pers.oos_excess_of_is_best.median()),
        median_oos_excess_all_rules_pct=float(pers.oos_excess_median_rule.median()),
        pct_is_best_still_top_half=float(100 * (pers.oos_rank_of_is_best <= pers.n_rules / 2).mean()),
        spearman_is_oos_all=float(pd.Series(is_all).rank().corr(pd.Series(oos_all).rank())))
    return out


def index_tests(rng) -> pd.DataFrame:
    df = core.load_ohlc("^NSEI")
    rb = core.buy_and_hold_returns(df)
    rows = []
    for rule, spec in rules():
        sig = signals(df, spec)
        for fill in ("next_open", "same_close"):
            for cname in core.COSTS:
                cm, sl = core.costs_for(cname, df.index)
                rs = core.strategy_returns(df, sig, fill, cm, sl).returns
                t, p = stats.hac_mean_test(rs[1:] - rb[1:])
                sd, z, pz = stats.sharpe_diff_test(rs[1:], rb[1:])
                rows.append(dict(rule=rule, fill=fill, costs=cname, cagr=core.cagr(rs), bh_cagr=core.cagr(rb),
                                 sharpe=core.sharpe(rs), bh_sharpe=core.sharpe(rb), max_dd=core.max_dd(rs),
                                 bh_max_dd=core.max_dd(rb), hac_t=t, hac_p=p, sharpe_diff=sd, lw_p=pz))
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    symbols = core.study_symbols()
    frames, common, bh, panels, events = build(symbols)
    per = per_config_table(bh, panels); per.to_csv(OUT / "per_config.csv", index=False)
    summ = pd.concat([bootstrap_summary(common, bh, panels, L, rng) for L in BLOCKS])
    summ.to_csv(OUT / "bootstrap_summary.csv", index=False)
    fb = fill_bias_bootstrap(common, panels, rng); fb.to_csv(OUT / "fill_bias_ci.csv", index=False)
    gm = gap_mechanism(events); gm.to_csv(OUT / "gap_mechanism.csv", index=False)
    dc = decomposition(events); dc.to_csv(OUT / "overnight_intraday.csv", index=False)
    it = index_tests(rng); it.to_csv(OUT / "index_tests.csv", index=False)
    sn = snooping(common, bh, panels, rng)
    honest = per[(per.fill == "next_open") & (per.costs == "realistic")]
    sig = honest.groupby("rule").agg(
        n=("symbol", "count"),
        pct_hac_p05_pos=("hac_t", lambda x: 100 * (x > 1.96).mean()),
        pct_hac_p05_neg=("hac_t", lambda x: 100 * (x < -1.96).mean()),
        pct_lw_sharpe_better_p05=("lw_z", lambda x: 100 * (x > 1.96).mean()),
        pct_lw_sharpe_worse_p05=("lw_z", lambda x: 100 * (x < -1.96).mean()),
        median_sharpe_diff=("sharpe_diff", "median")).reset_index()
    sig.to_csv(OUT / "per_stock_significance.csv", index=False)
    meta = dict(seed=SEED, B=B, blocks=BLOCKS, main_block=MAIN_BLOCK, n_stocks=len(symbols),
                common_days=len(common), rules=[r for r, _ in rules()], snooping=sn)
    (OUT / "analysis_summary.json").write_text(json.dumps(meta, indent=2, default=float))
    print(json.dumps(sn, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
