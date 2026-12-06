"""Secondary analyses that need no new Claude calls: temperature calibration,
recency-vs-cumulative conditional logit, and per-participant error analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import spearmanr

P_MIN = 1e-6
LOG_T_BOUNDS = (np.log(0.05), np.log(20.0))


# ---------------------------------------------------------------- calibration
def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    """Clip at 1e-6 (stated probabilities can be exactly 0), raise to 1/T, renormalise."""
    logp = np.log(np.clip(P, P_MIN, 1.0)) / T
    logp -= logp.max(axis=1, keepdims=True)
    Q = np.exp(logp)
    return Q / Q.sum(axis=1, keepdims=True)


def _mean_nll(P: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(P[np.arange(len(y)), y], P_MIN, 1.0)).mean())


def fit_temperature(P: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(lambda lt: _mean_nll(apply_temperature(P, np.exp(lt)), y),
                          bounds=LOG_T_BOUNDS, method="bounded")
    return float(np.exp(res.x))


def loo_calibrate(P: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """Leave-one-participant-out temperature scaling. For each participant, T is fitted
    on all OTHER participants' trials and applied to that participant's trials.
    Returns (calibrated probabilities, {participant: T})."""
    out = np.empty_like(P)
    temps = {}
    for g in np.unique(groups):
        test = groups == g
        T = fit_temperature(P[~test], y[~test])
        out[test] = apply_temperature(P[test], T)
        temps[g] = T
    return out, temps


# ---------------------------------------------------------------- conditional logit
def _clogit_loss(beta, X, target):
    """Cross-entropy of softmax(X @ beta) over options against target distributions.
    X: (n_trials, k, d); target: (n_trials, k), one-hot (human) or soft (Claude)."""
    u = X @ beta
    u = u - u.max(axis=1, keepdims=True)
    logp = u - np.log(np.exp(u).sum(axis=1, keepdims=True))
    loss = -(target * logp).sum() / len(X)
    p = np.exp(logp)
    grad = -np.einsum("nk,nkd->d", target - p * target.sum(1, keepdims=True), X) / len(X)
    return loss, grad


def fit_clogit(X: np.ndarray, target: np.ndarray) -> np.ndarray:
    res = minimize(_clogit_loss, np.zeros(X.shape[2]), args=(X, target), jac=True,
                   method="L-BFGS-B")
    return res.x


def relative_cumulative_weight(beta: np.ndarray) -> float:
    """rho = beta_cum / (|beta_cum| + |beta_rec|): scale-free share of weight on the
    cumulative predictor (Claude's soft targets are flatter, so raw betas shrink)."""
    return float(beta[0] / (abs(beta[0]) + abs(beta[1])))


def recency_analysis(X: np.ndarray, human: np.ndarray, claude: np.ndarray,
                     groups: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Pooled conditional logit (columns of X: z_cumulative, z_recency) fitted to human
    one-hot choices and to Claude's probability vectors; participant-clustered bootstrap."""
    def fit_all(idx):
        bh, bc = fit_clogit(X[idx], human[idx]), fit_clogit(X[idx], claude[idx])
        return np.r_[bh, bc, relative_cumulative_weight(bh), relative_cumulative_weight(bc)]

    point = fit_all(np.arange(len(X)))
    ug = np.unique(groups)
    rows_of = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    boots = np.array([fit_all(np.concatenate([rows_of[g] for g in rng.choice(ug, len(ug))]))
                      for _ in range(n_boot)])
    names = ["human_beta_cum", "human_beta_rec", "claude_beta_cum", "claude_beta_rec",
             "human_rho", "claude_rho"]
    out = {n: (point[i], *np.percentile(boots[:, i], [2.5, 97.5])) for i, n in enumerate(names)}
    # Claude minus human, with the bootstrap CI of the paired difference
    for name, c, h in [("diff_beta_cum", 2, 0), ("diff_beta_rec", 3, 1), ("diff_rho", 5, 4)]:
        out[name] = (point[c] - point[h], *np.percentile(boots[:, c] - boots[:, h], [2.5, 97.5]))
    return out


def verdict(ci_low: float, ci_high: float) -> str:
    """Pre-specified rule for 'Claude weights cumulative history more than humans do'."""
    if ci_low > 0:
        return "supported"
    if ci_high < 0:
        return "rejected"
    return "unclear"


# ---------------------------------------------------------------- error analysis
def spearman_boot(x: np.ndarray, y: np.ndarray, n_boot: int = 10_000, seed: int = 0):
    rho = spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.array([spearmanr(x[i], y[i]).statistic for i in idx])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(rho), float(lo), float(hi), float(spearmanr(x, y).pvalue)
