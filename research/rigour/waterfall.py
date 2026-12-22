"""One-sample cumulative decomposition: from the naive backtest to the honest result.

Referee M1/M2/M4/M7. Everything here shares:
  * one window: 1 Dec 2011 (first month whose previous-month risk-free rate is known) to 31 Dec 2025;
    signals use all data from Jan 2010, so no rule is still warming up when the window opens;
  * one estimand: the log-CAGR of an equal-weight, daily-rebalanced portfolio of the
    stocks in the universe that day, rule minus buy-and-hold built the same way; and, for
    the today's-constituents universe, the cross-sectional median of per-stock excess;
  * level-state positions: a rule is long whenever its condition holds (fast SMA above
    slow; trailing return positive at the last month end), so a stock entering the window
    or the index while the condition holds is bought at once, paying the entry cost;
  * the same treatment for buy-and-hold (position = 1): it pays entry and exit costs too.

Four switches, applied cumulatively in this order and also averaged over all 24 orders
(Shapley values, so the attribution does not depend on the order chosen):
  fills:     same-day close  ->  next-day open
  costs:     zero            ->  dated realistic (commission/charges + slippage, both sides)
  cash:      rf = 0          ->  OECD 3M interbank (previous month's average) on idle days
  universe:  today's 43 constituents with full history  ->  point-in-time NIFTY 50
             (each stock held only during index membership; sold at the next open after removal)
Bootstrap: stationary bootstrap of window days (mean block 20, B = 1000), the same resampled
days for every step, so increments get their own intervals.
Taxes are a further step computed by taxes.py on the today's-constituents book (not
bootstrapped; reported separately).
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd

from research.rigour import core, riskfree, stats
from research.rigour import survivorship as sv

WINDOW_START = pd.Timestamp("2011-12-01")
WINDOW_END = pd.Timestamp(core.END)
SEED, B, BLOCK = 20261224, 1000, 20
OUT = core.RESEARCH / "output" / "rigour"
FACTORS = ("fills", "costs", "cash", "universe")


def level_positions(df: pd.DataFrame, spec) -> np.ndarray:
    """Target position decided at each close: 1 long, 0 cash (nan-free; 0 until defined)."""
    kind, a, b = spec
    c = df["close"]
    if kind == "bh":
        return np.ones(len(df), dtype=int)
    if kind == "sma":
        f, s = c.rolling(a).mean(), c.rolling(b).mean()
        return ((f > s) & s.notna()).to_numpy(dtype=int)
    idx = df.index
    month_end = c.groupby([idx.year, idx.month]).tail(1)
    past = month_end.shift(a)
    tgt = (month_end / past - 1.0 > 0).where(past.notna())
    out = pd.Series(np.nan, index=idx)
    out.loc[tgt.index] = tgt.astype(float)
    return out.ffill().fillna(0).to_numpy(dtype=int)


def sleeve_returns(df, p, active, fill, cm, sl, rf):
    """Daily simple returns of one stock's sleeve and a mask of days it is in the portfolio.

    active[t]: the stock may be held on day t (window and index membership).
    next_open: q[t] = p[t] if active[t+1] else 0 is the target set at close t, executed at
    open t+1. same_close: q[t] = p[t] if active[t] and active[t+1] else 0, executed at close t.
    Returns (r, in_portfolio, held_at_close).
    """
    n = len(df)
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    cm = np.broadcast_to(np.asarray(cm, dtype=float) / 100.0, (n,))
    sl = sl / 100.0
    act_next = np.r_[active[1:], False]
    r = np.zeros(n)
    if fill == "next_open":
        q = np.where(act_next, p, 0)
        h_prev = np.r_[0, q[:-1]]          # held during day t (from open t) = q[t-1]
        h_prev2 = np.r_[0, 0, q[:-2]]      # held at close t-1 = q[t-2]
        c_prev = np.r_[np.nan, c[:-1]]
        hold = (h_prev2 == 1) & (h_prev == 1)
        enter = (h_prev2 == 0) & (h_prev == 1)
        leave = (h_prev2 == 1) & (h_prev == 0)
        idle = (h_prev2 == 0) & (h_prev == 0)
        r[hold] = c[hold] / c_prev[hold] - 1
        r[enter] = (c[enter] / (o[enter] * (1 + sl))) / (1 + cm[enter]) - 1
        r[leave] = (o[leave] * (1 - sl) * (1 - cm[leave])) / c_prev[leave] - 1
        r[idle] = rf[idle]
        held_close = h_prev
    else:
        q = np.where(active & act_next, p, 0)
        q_prev = np.r_[0, q[:-1]]
        c_prev = np.r_[np.nan, c[:-1]]
        hold = (q_prev == 1) & (q == 1)
        enter = (q_prev == 0) & (q == 1)
        leave = (q_prev == 1) & (q == 0)
        idle = (q_prev == 0) & (q == 0)
        r[hold] = c[hold] / c_prev[hold] - 1
        r[enter] = 1 / ((1 + sl) * (1 + cm[enter])) - 1 + rf[enter]
        r[leave] = (c[leave] / c_prev[leave]) * (1 - sl) * (1 - cm[leave]) - 1
        r[idle] = rf[idle]
        held_close = q
    in_port = active | (np.r_[False, active[:-1]] & (r != 0))   # include the exit day after removal
    return r, in_port, held_close


def _universes():
    """{'today': {sym: (df, active)}, 'pit': {...}} on the window."""
    out = {"today": {}, "pit": {}}
    for y in core.study_symbols():
        df = core.load_ohlc(y)
        out["today"][y] = (df, np.asarray((df.index >= WINDOW_START) & (df.index <= WINDOW_END)))
    spells = sv.membership()
    alias = {}
    if sv.ALIASES.exists():
        a = pd.read_csv(sv.ALIASES); alias = dict(zip(a.old_symbol, a.yahoo_symbol))
    for sym in sorted(spells.symbol.unique()):
        y = alias.get(sym, f"{sym}.NS")
        df = None if y == "NONE" else sv._load_any(y)
        if df is None or len(df) < 260:
            continue
        m = np.zeros(len(df), dtype=bool)
        for r in spells[spells.symbol == sym].itertuples():
            m |= np.asarray((df.index >= max(r.start, WINDOW_START)) & (df.index <= min(r.end, WINDOW_END)))
        if m.any():
            out["pit"][y] = (df, m)
    return out


def portfolio(series: dict, cal: pd.DatetimeIndex) -> np.ndarray:
    """Equal-weight daily-rebalanced portfolio return over the stocks in the portfolio each day."""
    R = pd.DataFrame({k: pd.Series(np.where(m, r, np.nan), index=i).reindex(cal) for k, (r, m, i) in series.items()})
    return R.mean(axis=1, skipna=True).fillna(0.0).to_numpy()


def compute():
    from research.rigour.analysis import rules
    U = _universes()
    # union of every stock's trading days (the ^NSEI calendar drops some exchange days)
    cal = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for u in U.values() for df, _ in u.values()])))
    cal = cal[(cal >= WINDOW_START) & (cal <= WINDOW_END)]
    specs = [("Buy-and-hold", ("bh", None, None))] + list(rules())
    combos = list(itertools.product((0, 1), repeat=4))          # (fills, costs, cash, universe)
    port = {}        # (rule, combo) -> daily returns on cal
    per_stock = {}   # (rule, combo) -> {sym: log-CAGR} for the today universe
    daily = {}       # (rule, combo) -> DataFrame of per-stock daily returns on cal (today universe)
    expo = {}        # rule -> mean exposure of the honest portfolio
    rf_cache = {}
    for name, spec in specs:
        for uni in ("today", "pit"):
            pos = {y: level_positions(df, spec) for y, (df, _) in U[uni].items()}
            for fills, costs, cash in itertools.product((0, 1), repeat=3):
                ser, held_all = {}, {}
                for y, (df, active) in U[uni].items():
                    if y not in rf_cache:
                        rf_cache[y] = riskfree.daily_rf(df.index).fillna(0.0).to_numpy()
                    rf = rf_cache[y] if cash else np.zeros(len(df))
                    cm, sl = core.costs_for("realistic", df.index) if costs else (0.0, 0.0)
                    r, m, h = sleeve_returns(df, pos[y], active, "next_open" if fills else "same_close", cm, sl, rf)
                    ser[y] = (r, m, df.index)
                    held_all[y] = pd.Series(np.where(active, h, np.nan), index=df.index).reindex(cal)
                combo = (fills, costs, cash, 1 if uni == "pit" else 0)
                port[(name, combo)] = portfolio(ser, cal)
                if combo == (1, 1, 1, 1):
                    expo[name] = float(np.nanmean(pd.DataFrame(held_all).to_numpy()))
                if uni == "today" and combo in ((1, 1, 0, 0), (1, 1, 1, 0)):
                    daily[(name, combo)] = pd.DataFrame({y: pd.Series(np.where(m, r, 0.0), index=i).reindex(cal).fillna(0.0)
                                                         for y, (r, m, i) in ser.items()})
                if uni == "today":
                    per_stock[(name, combo)] = {
                        y: stats.log_cagr(pd.Series(np.where(m, r, 0.0), index=i).reindex(cal).fillna(0.0).to_numpy())
                        for y, (r, m, i) in ser.items()}
    return cal, specs, combos, port, per_stock, expo, daily


def analyse(cal, specs, combos, port, per_stock, expo):
    rng = np.random.default_rng(SEED)
    idx = stats.stationary_bootstrap_indices(len(cal), B, BLOCK, rng)
    lc = stats.log_cagr
    order = [(0, 0, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (1, 1, 1, 0), (1, 1, 1, 1)]
    labels = ["naive (same-close, free, rf=0, today's list)", "+ next-open fills", "+ costs", "+ cash interest", "+ point-in-time universe"]
    rows, shap_rows, med_rows = [], [], []
    for name, _ in specs[1:]:
        ex = {cb: port[(name, cb)] for cb in combos}
        bh = {cb: port[("Buy-and-hold", cb)] for cb in combos}
        val = {cb: lc(ex[cb]) - lc(bh[cb]) for cb in combos}
        boot = {cb: np.array([lc(ex[cb][i]) - lc(bh[cb][i]) for i in idx]) for cb in order}
        for k, (cb, lab) in enumerate(zip(order, labels)):
            lo, hi = np.quantile(boot[cb], [0.025, 0.975])
            inc = val[cb] - val[order[k - 1]] if k else np.nan
            inc_lo, inc_hi = (np.quantile(boot[cb] - boot[order[k - 1]], [0.025, 0.975]) if k else (np.nan, np.nan))
            rows.append(dict(rule=name, step=k, label=lab, excess=val[cb], lo=lo, hi=hi,
                             increment=inc, inc_lo=inc_lo, inc_hi=inc_hi,
                             rule_cagr=lc(ex[cb]), bh_cagr=lc(bh[cb])))
        # Shapley value of each factor: average marginal contribution over all orders
        for f in range(4):
            contrib = []
            for perm in itertools.permutations(range(4)):
                state = [0, 0, 0, 0]
                for g in perm:
                    before = tuple(state); state[g] = 1; after = tuple(state)
                    if g == f:
                        contrib.append(val[after] - val[before]); break
            shap_rows.append(dict(rule=name, factor=FACTORS[f], shapley=float(np.mean(contrib)),
                                  min_over_orders=float(np.min(contrib)), max_over_orders=float(np.max(contrib))))
        for cb, lab in zip(order[:4], labels[:4]):
            ps, pb = per_stock[(name, cb)], per_stock[("Buy-and-hold", cb)]
            d = np.array([ps[y] - pb[y] for y in ps])
            med_rows.append(dict(rule=name, label=lab, median_excess=float(np.median(d)), pct_positive=100 * float((d > 0).mean())))
    W = pd.DataFrame(rows); S = pd.DataFrame(shap_rows); M = pd.DataFrame(med_rows)
    E = pd.DataFrame([dict(rule=k, exposure=v) for k, v in expo.items()])
    return W, S, M, E, idx


def exposure_and_timing(cal, specs, port, expo, idx):
    """Referee M2 (round 2): split the honest excess into exposure, gross timing and costs.

    Honest configuration: next-open fills, cash interest, point-in-time universe.
      total         = logCAGR(rule, net)   - logCAGR(BH, net)
      costs         = total - [logCAGR(rule, gross) - logCAGR(BH, gross)]     (gross = no costs)
      exposure      = logCAGR(mix, gross)  - logCAGR(BH, gross)
      gross timing  = logCAGR(rule, gross) - logCAGR(mix, gross)
    where mix = E * BH_gross + (1 - E) * rf, E = the rule's mean exposure. So
    total = exposure + gross timing + costs exactly. A beta-matched mix (E replaced by the OLS
    beta of the rule's daily excess return on BH's) is reported as a robustness check, since
    exposure matching is not unique.
    Treynor-Mazuy and Henriksson-Merton on monthly excess returns (gross of costs), HAC.
    The total timing contribution of TM is alpha + gamma * mean(x^2) (and alpha + gamma * mean(max(x,0))
    for HM): convexity (gamma > 0) can be bought with a negative alpha, and a daily long/cash rule
    measured monthly produces some convexity mechanically, so gamma alone is not evidence of skill.
    """
    rf = riskfree.daily_rf(cal).fillna(0.0).to_numpy()
    lc = stats.log_cagr
    net, gross = (1, 1, 1, 1), (1, 0, 1, 1)
    bh_n, bh_g = port[("Buy-and-hold", net)], port[("Buy-and-hold", gross)]
    month = cal.to_period("M")
    to_m = lambda d: pd.Series(np.log1p(d), index=cal).groupby(month).sum().pipe(np.expm1).to_numpy()
    rows = []
    for name, _ in specs[1:]:
        r_n, r_g = port[(name, net)], port[(name, gross)]
        E = expo[name]
        mix = E * bh_g + (1 - E) * rf
        beta = float(np.polyfit(bh_g - rf, r_g - rf, 1)[0])
        mix_b = beta * bh_g + (1 - beta) * rf
        total = lc(r_n) - lc(bh_n)
        costs = total - (lc(r_g) - lc(bh_g))
        exposure = lc(mix) - lc(bh_g)
        timing = lc(r_g) - lc(mix)
        boot_t = np.array([lc(r_g[i]) - lc(mix[i]) for i in idx])
        boot_tb = np.array([lc(r_g[i]) - lc(mix_b[i]) for i in idx])
        sd, _, lw_p = stats.sharpe_diff_test(r_g - rf, mix - rf)
        y, x = to_m(r_g) - to_m(rf), to_m(bh_g) - to_m(rf)
        tm_b, tm_V = _ols_hac(y, np.column_stack([np.ones_like(x), x, x ** 2]))
        hm_b, hm_V = _ols_hac(y, np.column_stack([np.ones_like(x), x, np.maximum(x, 0)]))
        w_tm = np.array([1.0, 0.0, float(np.mean(x ** 2))])
        w_hm = np.array([1.0, 0.0, float(np.mean(np.maximum(x, 0)))])
        tm_tot, hm_tot = w_tm @ tm_b, w_hm @ hm_b
        rows.append(dict(rule=name, exposure=E, beta=beta, excess_total=total, exposure_part=exposure,
                         gross_timing=timing, gross_timing_lo=np.quantile(boot_t, 0.025), gross_timing_hi=np.quantile(boot_t, 0.975),
                         costs_part=costs,
                         timing_vs_beta_matched=lc(r_g) - lc(mix_b),
                         tbm_lo=np.quantile(boot_tb, 0.025), tbm_hi=np.quantile(boot_tb, 0.975),
                         sharpe_diff_vs_matched_gross=sd, lw_p_vs_matched_gross=lw_p,
                         tm_alpha_ann=12 * tm_b[0], tm_gamma=tm_b[2], tm_gamma_t=tm_b[2] / np.sqrt(tm_V[2, 2]),
                         tm_total_timing_ann=12 * tm_tot, tm_total_t=tm_tot / np.sqrt(w_tm @ tm_V @ w_tm),
                         hm_alpha_ann=12 * hm_b[0], hm_gamma=hm_b[2], hm_gamma_t=hm_b[2] / np.sqrt(hm_V[2, 2]),
                         hm_total_timing_ann=12 * hm_tot, hm_total_t=hm_tot / np.sqrt(w_hm @ hm_V @ w_hm)))
    return pd.DataFrame(rows)


def _ols_hac(y, X):
    """OLS coefficients and their Newey-West HAC covariance matrix."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    L = stats.nw_lag(len(y))
    XtX_inv = np.linalg.inv(X.T @ X)
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    return beta, XtX_inv @ S @ XtX_inv


def per_stock_inference(cal, specs, daily, rf_full, idx):
    """Referee round 2 item 5: the per-stock tests on the waterfall design (today's 43, window,
    level-state positions, next-open, dated costs), with and without cash interest.

    Bootstrap intervals are for the cross-sectional median over this FIXED set of 43 stocks with
    time resampled, not for 'the median NIFTY stock'."""
    out, tabs = {}, []
    lc = stats.log_cagr
    cut = int(np.searchsorted(cal, pd.Timestamp("2019-01-01")))
    for combo, tag in (((1, 1, 0, 0), "rf0"), ((1, 1, 1, 0), "cash_interest")):
        BH = daily[("Buy-and-hold", combo)]
        syms = list(BH.columns)
        RB = BH.to_numpy()
        rf = rf_full if combo[2] else np.zeros(len(cal))
        cols, names = [], []
        for name, _ in specs[1:]:
            RS = daily[(name, combo)][syms].to_numpy()
            ex = lc(RS) - lc(RB)
            bmed = np.array([np.median(lc(RS[i]) - lc(RB[i])) for i in idx])
            bbeat = np.array([100 * ((lc(RS[i]) - lc(RB[i])) > 0).mean() for i in idx])
            sig_pos = sig_neg = lw_b = lw_w = 0
            for j, sym in enumerate(syms):
                d = RS[:, j] - RB[:, j]
                t, p = stats.hac_mean_test(d)
                sd, _, pz = stats.sharpe_diff_test(RS[:, j] - rf, RB[:, j] - rf)
                sig_pos += (p < 0.05) and t > 0; sig_neg += (p < 0.05) and t < 0
                lw_b += (pz < 0.05) and sd > 0; lw_w += (pz < 0.05) and sd < 0
                cols.append(d); names.append((sym, name))
            n = len(syms)
            tabs.append(dict(config=tag, rule=name, median_excess=float(np.median(ex)),
                             lo=np.quantile(bmed, .025), hi=np.quantile(bmed, .975),
                             pct_beat=100 * float((ex > 0).mean()), beat_lo=np.quantile(bbeat, .025), beat_hi=np.quantile(bbeat, .975),
                             pct_sig_better=100 * sig_pos / n, pct_sig_worse=100 * sig_neg / n,
                             pct_lw_better=100 * lw_b / n, pct_lw_worse=100 * lw_w / n))
        D = np.column_stack(cols)
        T = D.shape[0]
        res = dict(K=D.shape[1], spa=stats.spa_reality_check(D, idx))
        IR = D.mean(axis=0) / D.std(axis=0, ddof=1); k = int(np.argmax(IR))
        s_ = pd.Series(D[:, k])
        res["dsr_best_vs_bh"] = dict(stock=names[k][0], rule=names[k][1],
                                     **stats.deflated_sharpe(IR[k], IR, T, float(s_.skew()), float(s_.kurt() + 3)))
        res["pbo_vs_bh"] = stats.pbo_cscv(D, S=16)
        pers = []
        for sym in syms:
            ks = [i for i, nm in enumerate(names) if nm[0] == sym]
            is_m, oos_m = D[:cut, ks].mean(axis=0), D[cut:, ks].mean(axis=0)
            b = int(np.argmax(is_m))
            pers.append((oos_m[b], np.median(oos_m), int((oos_m > oos_m[b]).sum()) + 1, len(ks)))
        pers = np.array(pers)
        res["oos_persistence_2019_2025"] = dict(
            median_oos_excess_of_is_best_pct=float(np.median(pers[:, 0])) * 252 * 100,
            median_oos_excess_all_rules_pct=float(np.median(pers[:, 1])) * 252 * 100,
            pct_is_best_still_top_half=float(100 * (pers[:, 2] <= pers[:, 3] / 2).mean()),
            spearman_is_oos_all=float(pd.Series(D[:cut].mean(0)).rank().corr(pd.Series(D[cut:].mean(0)).rank())))
        out[tag] = res
    return pd.DataFrame(tabs), out


def subperiods(cal, specs, port):
    """Referee minor 14: honest excess by sub-period."""
    honest = (1, 1, 1, 1)
    bh = port[("Buy-and-hold", honest)]
    rows = []
    for a, b in [("2011-12-01", "2014-12-31"), ("2015-01-01", "2019-12-31"), ("2020-01-01", "2025-12-31")]:
        m = np.asarray((cal >= a) & (cal <= b))
        for name, _ in specs[1:]:
            r = port[(name, honest)]
            rows.append(dict(period=f"{a[:4]}-{b[:4]}", rule=name, excess=stats.log_cagr(r[m]) - stats.log_cagr(bh[m]),
                             rule_cagr=stats.log_cagr(r[m]), bh_cagr=stats.log_cagr(bh[m])))
    return pd.DataFrame(rows)


def main() -> None:
    cal, specs, combos, port, per_stock, expo, daily = compute()
    W, S, M, E, idx = analyse(cal, specs, combos, port, per_stock, expo)
    T = exposure_and_timing(cal, specs, port, expo, idx)
    P = subperiods(cal, specs, port)
    rf_full = riskfree.daily_rf(cal).fillna(0.0).to_numpy()
    I, snoop = per_stock_inference(cal, specs, daily, rf_full, idx)
    W.to_csv(OUT / "waterfall.csv", index=False)
    S.to_csv(OUT / "waterfall_shapley.csv", index=False)
    M.to_csv(OUT / "waterfall_per_stock_median.csv", index=False)
    T.to_csv(OUT / "exposure_timing.csv", index=False)
    P.to_csv(OUT / "subperiods.csv", index=False)
    I.to_csv(OUT / "per_stock_inference_v2.csv", index=False)
    (OUT / "snooping_v2.json").write_text(json.dumps(snoop, indent=1, default=float))
    pd.DataFrame({f"{n}|{''.join(map(str, cb))}": v for (n, cb), v in port.items()}, index=cal).to_csv(OUT / "waterfall_series.csv")
    (OUT / "waterfall_meta.json").write_text(json.dumps(dict(window=[str(cal[0].date()), str(cal[-1].date())], days=len(cal),
                                                            seed=SEED, B=B, block=BLOCK, calendar="union of stock trading days"), indent=1))
    pd.set_option("display.width", 250)
    for X in (W, S, M, T, P, I):
        print(X.round(2).to_string(index=False)); print()
    print(json.dumps(snoop, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
