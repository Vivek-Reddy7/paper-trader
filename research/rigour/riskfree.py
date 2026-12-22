"""Risk-free rate: excess-return Sharpe ratios, and crediting interest on idle cash.

Series: OECD Main Economic Indicators, India, 3-month interbank rate (IR3TIB),
monthly, % a year, downloaded from the OECD SDMX API (research/data/external/
oecd_ind_ir3tib.csv; URL and SHA-256 in RIGOUR_RESULTS.md). It starts in
Nov 2011, so every risk-free calculation uses 1 Nov 2011 - 31 Dec 2025 and
nothing is backfilled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.rigour import core, stats

RF_FILE = core.RESEARCH / "data" / "external" / "oecd_ind_ir3tib.csv"
RF_START = pd.Timestamp("2011-12-01")  # first month whose previous-month rate exists


def daily_rf(index: pd.DatetimeIndex) -> pd.Series:
    m = pd.read_csv(RF_FILE)[["TIME_PERIOD", "OBS_VALUE"]]
    m["p"] = pd.PeriodIndex(m.TIME_PERIOD, freq="M")
    rate = m.set_index("p").OBS_VALUE
    per = index.to_period("M") - 1   # previous month's average: known before the month starts
    annual = pd.Series(rate.reindex(per).to_numpy(), index=index)
    return (1 + annual / 100.0) ** (1 / 252) - 1


def with_cash_interest(r: np.ndarray, held: np.ndarray, rf: np.ndarray) -> np.ndarray:
    """Add interest on days that started in cash (fully out of the market at the prior close).

    Entry days (bought at the open) earn no interest; exit days (sold at the open)
    are also ignored, a slight understatement in the strategy's favour of buy-and-hold."""
    prev = np.roll(held, 1); prev[0] = 0
    out = r.copy()
    idle = (prev == 0) & (held == 0)
    out[idle] = (1 + r[idle]) * (1 + rf[idle]) - 1
    return out


def run(symbols) -> tuple[pd.DataFrame, dict]:
    from research.rigour.analysis import rules, signals
    cm, sl = core.COSTS["realistic"]
    rows, D_cols = [], []
    for s in symbols:
        df = core.load_ohlc(s)
        rf_all = daily_rf(df.index)
        keep = np.asarray(df.index >= RF_START)
        rb_all = core.buy_and_hold_returns(df)
        rb, rf = rb_all[keep], rf_all.to_numpy()[keep]
        for name, spec in rules():
            run_ = core.strategy_returns(df, signals(df, spec), "next_open", *core.costs_for("realistic", df.index))
            r0 = run_.returns[keep]
            rc = with_cash_interest(run_.returns, run_.held, rf_all.fillna(0).to_numpy())[keep]
            t, p = stats.hac_mean_test(rc[1:] - rb[1:])
            sd_x, _, lw_p_x = stats.sharpe_diff_test(rc[1:] - rf[1:], rb[1:] - rf[1:])
            rows.append(dict(symbol=s.removesuffix(".NS"), rule=name,
                             sharpe_rf0=core.sharpe(r0), sharpe_excess=core.sharpe(rc, rf),
                             bh_sharpe_rf0=core.sharpe(rb), bh_sharpe_excess=core.sharpe(rb, rf),
                             cagr_no_interest=core.cagr(r0), cagr_with_interest=core.cagr(rc), bh_cagr=core.cagr(rb),
                             excess_with_interest=core.cagr(rc) - core.cagr(rb), hac_t_with_interest=t,
                             sharpe_diff_excess=sd_x, lw_p_excess=lw_p_x,
                             exposure=float(run_.held[keep].mean() * 100)))
            D_cols.append(pd.Series(rc[1:] - rb[1:], index=df.index[keep][1:]))
    d = pd.DataFrame(rows)
    D = pd.concat(D_cols, axis=1, join="inner").to_numpy()
    rng = np.random.default_rng(20261222)
    idx = stats.stationary_bootstrap_indices(D.shape[0], 1000, 20, rng)
    return d, stats.spa_reality_check(D, idx)
