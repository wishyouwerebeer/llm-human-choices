import numpy as np
import pytest

from src.data import LOCAL_FILE
from src.diagnostics import (apply_temperature, fit_clogit, fit_temperature, loo_calibrate,
                             relative_cumulative_weight, spearman_boot, verdict)
from src.models import Q0, cumulative_means, q_probs, q_values


def test_temperature_identity_and_zeros():
    P = np.array([[0.7, 0.3, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]])
    Q = apply_temperature(P, 1.0)
    assert np.all(Q > 0) and np.allclose(Q.sum(1), 1)
    assert np.allclose(Q[0, :2], [0.7, 0.3], atol=1e-5)
    flat = apply_temperature(P, 1e6)
    assert np.allclose(flat, 0.25, atol=1e-4)


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1, (4000, 4))
    true = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=p) for p in true])
    overconfident = apply_temperature(true, 0.5)       # sharpened stated probabilities
    T = fit_temperature(overconfident, y)
    assert 1.6 < T < 2.5                               # undoes the sharpening (true T = 2)


def test_loo_calibration_never_uses_held_out_participant():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(4), size=60)
    y = rng.integers(0, 4, 60)
    groups = np.repeat(["a", "b", "c"], 20)
    _, temps = loo_calibrate(P, y, groups)
    y2 = y.copy(); y2[groups == "a"] = (y2[groups == "a"] + 1) % 4
    _, temps2 = loo_calibrate(P, y2, groups)
    assert np.isclose(temps["a"], temps2["a"])        # 'a' labels do not affect its own T
    assert not np.isclose(temps["b"], temps2["b"])


def _simulate_clogit(beta, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4, 2))
    u = X @ beta
    P = np.exp(u) / np.exp(u).sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=p) for p in P])
    return X, np.eye(4)[y], P


def test_clogit_recovers_coefficients_hard_and_soft_targets():
    beta = np.array([0.4, 1.2])
    X, onehot, P = _simulate_clogit(beta)
    assert np.allclose(fit_clogit(X, onehot), beta, atol=0.15)
    assert np.allclose(fit_clogit(X, P), beta, atol=1e-3)  # soft targets: exact optimum


def test_relative_weight_and_verdict():
    assert relative_cumulative_weight(np.array([1.0, 3.0])) == 0.25
    assert np.isclose(relative_cumulative_weight(np.array([2.0, 6.0])), 0.25)  # scale-free
    assert verdict(0.1, 0.3) == "supported"
    assert verdict(-0.3, -0.1) == "rejected"
    assert verdict(-0.1, 0.2) == "unclear"


def test_value_predictors():
    c = np.array([0, 0, 1, 0])
    r = np.array([20.0, 40.0, 80.0, 60.0])
    cum = cumulative_means(c, r, 4)
    assert np.allclose(cum[0], Q0) and np.allclose(cum[3], [0.3, 0.8, Q0, Q0])
    q = q_values([1.0], c, r, 4)                       # alpha = 1: last reward of each option
    assert np.allclose(q[3], [0.4, 0.8, Q0, Q0])
    P = q_probs([0.3, 5.0], c, r, 4)
    q3 = q_values([0.3], c, r, 4)
    assert np.allclose(P, np.exp(5 * q3) / np.exp(5 * q3).sum(1, keepdims=True))


def test_spearman_boot_perfect_monotone():
    x = np.arange(30.0)
    rho, lo, hi, _ = spearman_boot(x, x ** 3, n_boot=200)
    assert np.isclose(rho, 1.0) and np.isclose(lo, 1.0)


@pytest.mark.skipif(not LOCAL_FILE.exists(), reason="needs data/ (created by run_all.py)")
def test_confirmatory_sample_is_fresh_and_fixed():
    from src.data import eligible_participants, sample_confirmatory, sample_participants
    conf, pilot = sample_confirmatory(), sample_participants()
    assert len(conf) == 60 and len({p.pid for p in conf}) == 60
    assert not ({p.pid for p in conf} & {p.pid for p in pilot})
    assert all(p.n_trials >= 140 for p in conf)
    assert len(eligible_participants()) == 779
    assert [p.pid for p in sample_confirmatory()] == [p.pid for p in conf]
