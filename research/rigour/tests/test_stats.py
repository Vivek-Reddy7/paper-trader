"""Checks of the inference code. Run: PYTHONPATH=src:. .venv/bin/python -m pytest research/rigour/tests -q"""
import numpy as np

from research.rigour import stats


def _panel(T=1500, K=30, good_mean=0.0, seed=1):
    rng = np.random.default_rng(seed)
    D = rng.normal(0, 0.01, (T, K))
    D[:, 1:] -= 0.002          # 29 clearly poor models
    D[:, 0] += good_mean       # one model with mean good_mean
    return D, stats.stationary_bootstrap_indices(T, 400, 10, np.random.default_rng(seed + 1))


def test_spa_no_larger_than_rc_with_poor_models():
    # Hansen's SPA_c drops very poor models from the null, so it must not be less powerful than RC.
    D, idx = _panel(good_mean=0.0003)
    r = stats.spa_reality_check(D, idx)
    assert r["spa_p"] <= r["rc_p"] + 1e-12


def test_spa_rejects_a_clearly_good_model():
    D, idx = _panel(good_mean=0.0015)
    assert stats.spa_reality_check(D, idx)["spa_p"] < 0.05


def test_spa_does_not_reject_under_null():
    D, idx = _panel(good_mean=0.0)
    assert stats.spa_reality_check(D, idx)["spa_p"] > 0.10


def test_nw_lag_rule():
    assert stats.nw_lag(3946) == int(np.floor(4 * (3946 / 100) ** (2 / 9)))
