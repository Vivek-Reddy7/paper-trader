"""Statistical tools: HAC tests, Sharpe-difference test, bootstraps, data-snooping tests.

References (verified in Quantpedia_SSRN_Paper/LITERATURE_REVIEW.md):
  Newey & West (1987) HAC variance; Newey-West (1994) rule-of-thumb automatic lag rule.
  Ledoit & Wolf (2008), J. Empirical Finance, Sharpe-ratio difference (HAC delta method).
  Politis & Romano (1994), stationary bootstrap.
  White (2000) Reality Check; Hansen (2005) SPA test; Romano & Wolf (2005) stepdown.
  Bailey & Lopez de Prado (2014) deflated Sharpe ratio; Bailey et al. (2017) PBO by CSCV.
"""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import numpy as np

N01 = NormalDist()


def nw_lag(T: int) -> int:
    return int(math.floor(4 * (T / 100.0) ** (2.0 / 9.0)))


def nw_cov(y: np.ndarray, lag: int | None = None) -> np.ndarray:
    """Newey-West long-run covariance of the columns of y (T x k), demeaned inside."""
    y = np.atleast_2d(y.T).T if y.ndim == 1 else y
    T = y.shape[0]
    lag = nw_lag(T) if lag is None else lag
    e = y - y.mean(axis=0)
    S = e.T @ e / T
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        G = e[l:].T @ e[:-l] / T
        S += w * (G + G.T)
    return S


def hac_mean_test(d: np.ndarray) -> tuple[float, float]:
    """t-stat and two-sided p-value for mean(d) = 0 with Newey-West SE."""
    T = len(d)
    v = nw_cov(d.reshape(-1, 1))[0, 0]
    se = math.sqrt(v / T) if v > 0 else float("nan")
    t = d.mean() / se if se and se > 0 else float("nan")
    p = 2 * (1 - N01.cdf(abs(t))) if t == t else float("nan")
    return t, p


def sharpe_diff_test(r1: np.ndarray, r2: np.ndarray) -> tuple[float, float, float]:
    """Ledoit-Wolf (2008) HAC test of SR(r1) - SR(r2) = 0 (daily, unannualised inputs).

    Returns (annualised difference, z, two-sided p)."""
    T = len(r1)
    m1, m2 = r1.mean(), r2.mean()
    g1, g2 = (r1 ** 2).mean(), (r2 ** 2).mean()
    s1, s2 = g1 - m1 ** 2, g2 - m2 ** 2
    diff = m1 / math.sqrt(s1) - m2 / math.sqrt(s2)
    grad = np.array([g1 / s1 ** 1.5, -g2 / s2 ** 1.5, -m1 / (2 * s1 ** 1.5), m2 / (2 * s2 ** 1.5)])
    y = np.column_stack([r1, r2, r1 ** 2, r2 ** 2])
    Psi = nw_cov(y)
    se = math.sqrt(grad @ Psi @ grad / T)
    z = diff / se
    return diff * math.sqrt(252), z, 2 * (1 - N01.cdf(abs(z)))


def stationary_bootstrap_indices(T: int, B: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """B x T index matrix (Politis & Romano 1994), wrapping around the sample."""
    p = 1.0 / mean_block
    idx = np.empty((B, T), dtype=np.int64)
    starts = rng.integers(0, T, size=(B, T))
    newblock = rng.random((B, T)) < p
    newblock[:, 0] = True
    cur = np.empty(B, dtype=np.int64)
    for t in range(T):
        cur = np.where(newblock[:, t], starts[:, t], (cur + 1) % T)
        idx[:, t] = cur
    return idx


def log_cagr(r: np.ndarray, axis: int = 0) -> np.ndarray:
    """Annualised growth from mean log return, in percent."""
    return (np.exp(252 * np.log1p(r).mean(axis=axis)) - 1.0) * 100.0


def spa_reality_check(D: np.ndarray, idx: np.ndarray) -> dict:
    """White RC and Hansen SPA (consistent) p-values for H0: max_k E[d_k] <= 0.

    D: T x K relative-performance series (strategy minus benchmark)."""
    T, K = D.shape
    dbar = D.mean(axis=0)
    omega = np.sqrt(np.array([nw_cov(D[:, k:k + 1])[0, 0] for k in range(K)]))
    omega = np.where(omega > 0, omega, np.nan)
    t_obs = math.sqrt(T) * dbar / omega
    rc_obs = math.sqrt(T) * dbar.max()
    spa_obs = max(np.nanmax(t_obs), 0.0)
    thresh = -math.sqrt(2 * math.log(math.log(T)))
    mu_c = np.where(t_obs <= thresh, dbar, 0.0)  # Hansen's mu_hat^c: d_bar for very poor models, else 0
    B = idx.shape[0]
    rc_b, spa_b, maxt_b = np.empty(B), np.empty(B), np.empty(B)
    for b in range(B):
        db = D[idx[b]].mean(axis=0)
        rc_b[b] = math.sqrt(T) * (db - dbar).max()
        # Hansen (2005) SPA_c: Z* = d* - d_bar + mu_c, i.e. recentre only models that are not
        # "very poor"; very poor models keep their negative mean and drop out of the max.
        spa_b[b] = max(np.nanmax(math.sqrt(T) * (db - dbar + mu_c) / omega), 0.0)
        maxt_b[b] = np.nanmax(math.sqrt(T) * (db - dbar) / omega)
    # Romano-Wolf stepdown on studentised statistics (single-step critical value of max-t, iterated)
    order = np.argsort(-t_obs)
    active = np.ones(K, dtype=bool)
    rejected = np.zeros(K, dtype=bool)
    Tb = np.empty((B, K))
    for b in range(B):
        Tb[b] = math.sqrt(T) * (D[idx[b]].mean(axis=0) - dbar) / omega
    while True:
        crit = np.quantile(np.nanmax(Tb[:, active], axis=1), 0.95)
        newly = active & (t_obs > crit)
        if not newly.any():
            break
        rejected |= newly
        active &= ~newly
        if not active.any():
            break
    return dict(K=K, best_mean_daily=float(dbar.max()), best_t=float(np.nanmax(t_obs)),
                rc_p=float((rc_b >= rc_obs).mean()), spa_p=float((spa_b >= spa_obs).mean()),
                rw_rejections=int(rejected.sum()), n_t_above_3=int((t_obs > 3).sum()),
                n_t_above_196=int((t_obs > 1.96).sum()), n_t_below_minus196=int((t_obs < -1.96).sum()))


def deflated_sharpe(sr_best_daily: float, sr_trials_daily: np.ndarray, T: int, skew: float, kurt: float) -> dict:
    """Bailey & Lopez de Prado (2014). Inputs are per-period (daily) Sharpe ratios."""
    K = len(sr_trials_daily)
    var_sr = float(np.var(sr_trials_daily, ddof=1))
    g = 0.5772156649
    sr0 = math.sqrt(var_sr) * ((1 - g) * N01.inv_cdf(1 - 1.0 / K) + g * N01.inv_cdf(1 - 1.0 / (K * math.e)))
    num = (sr_best_daily - sr0) * math.sqrt(T - 1)
    den = math.sqrt(1 - skew * sr_best_daily + (kurt - 1) / 4.0 * sr_best_daily ** 2)
    return dict(K=K, sr_best_ann=sr_best_daily * math.sqrt(252), sr0_ann=sr0 * math.sqrt(252),
                dsr=N01.cdf(num / den))


def pbo_cscv(M: np.ndarray, S: int = 16) -> dict:
    """Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado & Zhu 2017).

    M: T x N performance series (here relative to buy-and-hold); metric = mean.
    Uses the median-rank logit definition."""
    T, N = M.shape
    blocks = np.array_split(np.arange(T), S)
    sums = np.stack([M[b].sum(axis=0) for b in blocks])
    counts = np.array([len(b) for b in blocks])
    logits, oos_best, oos_median = [], [], []
    for combo in itertools.combinations(range(S), S // 2):
        isb = np.zeros(S, dtype=bool); isb[list(combo)] = True
        is_perf = sums[isb].sum(axis=0) / counts[isb].sum()
        oos_perf = sums[~isb].sum(axis=0) / counts[~isb].sum()
        n_star = int(np.argmax(is_perf))
        rank = (oos_perf < oos_perf[n_star]).sum() + 0.5 * ((oos_perf == oos_perf[n_star]).sum() - 1) + 1
        w = rank / (N + 1)
        logits.append(math.log(w / (1 - w)))
        oos_best.append(oos_perf[n_star]); oos_median.append(np.median(oos_perf))
    logits = np.array(logits)
    return dict(N=N, S=S, combos=len(logits), pbo=float((logits <= 0).mean()),
                oos_best_mean_daily=float(np.mean(oos_best)), oos_median_mean_daily=float(np.mean(oos_median)))
