"""Metrics, paired statistics, behavioural signatures and figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

P_MIN = 1e-6
N_BOOT = 10_000
BOOT_SEED = 0
LLM = "Claude (Haiku)"
LLM_CAL = "Claude (Haiku, calibrated)"
MODEL_ORDER = ["Uniform", "WSLS", "Q-learning", "Sticky Q-learning", LLM, LLM_CAL]
COGNITIVE = ["WSLS", "Q-learning", "Sticky Q-learning"]
COLORS = {"Human": "#4a4a4a", "Uniform": "#b8b8b8", "WSLS": "#e6a23c",
          "Q-learning": "#5b8fd9", "Sticky Q-learning": "#2c5aa0", LLM: "#c8553d",
          LLM_CAL: "#e8a090"}
SONNET_LOW = "Claude (Sonnet, effort low)"
SONNET_HIGH = "Claude (Sonnet, effort high)"
SONNET_MAX = "Claude (Sonnet, effort max)"  # pre-registered; full run postponed (usage limits)
EXPLORATORY_LLMS = [LLM, SONNET_LOW, SONNET_HIGH]


def calibrated_label(llm: str) -> str:
    return llm[:-1] + ", calibrated)"


EXPLORATORY_ORDER = (["Uniform", "WSLS", "Q-learning", "Sticky Q-learning"]
                     + [m for llm in EXPLORATORY_LLMS for m in (llm, calibrated_label(llm))])
COLORS.update({SONNET_LOW: "#7b5ea7", calibrated_label(SONNET_LOW): "#b9a6d4",
               SONNET_HIGH: "#3c8d5a", calibrated_label(SONNET_HIGH): "#9ccaa9"})
SAMPLE_COLORS = {"Pilot": "#b8b8b8", "Confirmatory": "#c8553d", "Pooled": "#4a4a4a"}


def trial_metrics(probs: np.ndarray, choice: int) -> dict:
    """NLL (clipped), accuracy, Brier.

    Accuracy is the expected argmax accuracy under random tie-breaking: if the choice
    is among m options tied for the maximum probability, it scores 1/m. (Plain
    np.argmax would always pick the first-listed option on ties, so a uniform
    predictor's accuracy would equal the human base rate of the first-listed option.)
    """
    y = np.zeros_like(probs)
    y[choice] = 1.0
    is_max = np.isclose(probs, probs.max())
    return {
        "nll": float(-np.log(np.clip(probs[choice], P_MIN, 1.0))),
        "accuracy": float(is_max[choice] / is_max.sum()),
        "brier": float(((probs - y) ** 2).sum()),
    }


def participant_summary(pred: pd.DataFrame) -> pd.DataFrame:
    return (pred.groupby(["participant", "model"])[["nll", "accuracy", "brier"]]
            .mean().reset_index())


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def model_summary(psum: pd.DataFrame, order: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for m in [m for m in (order or MODEL_ORDER) if m in psum.model.unique()]:
        d = psum[psum.model == m]
        lo, hi = bootstrap_mean_ci(d.nll.to_numpy())
        rows.append({"model": m, "mean_nll": d.nll.mean(), "nll_ci_low": lo, "nll_ci_high": hi,
                     "accuracy": d.accuracy.mean(), "brier": d.brier.mean()})
    return pd.DataFrame(rows)


HIGHER_IS_BETTER = {"nll": False, "brier": False, "accuracy": True}


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family = the comparisons passed in)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_stats(psum: pd.DataFrame, target: str = LLM, metric: str = "nll") -> pd.DataFrame:
    """Per-participant differences in a metric (target - baseline), 95% bootstrap CI,
    two-sided Wilcoxon signed-rank p (Holm-adjusted across baselines), and the number
    of participants for whom the target is strictly better."""
    wide = psum.pivot(index="participant", columns="model", values=metric)
    rows = []
    for b in [m for m in MODEL_ORDER if m in wide.columns and m != target]:
        diff = (wide[target] - wide[b]).to_numpy()
        lo, hi = bootstrap_mean_ci(diff)
        p = wilcoxon(diff, alternative="two-sided").pvalue if np.any(diff != 0) else 1.0
        better = diff > 0 if HIGHER_IS_BETTER[metric] else diff < 0
        rows.append({"metric": metric, "baseline": b, "mean_diff": diff.mean(),
                     "ci_low": lo, "ci_high": hi, "wilcoxon_p": float(p),
                     "n_target_better": int(better.sum()), "n_participants": len(diff)})
    out = pd.DataFrame(rows)
    out.insert(out.columns.get_loc("wilcoxon_p") + 1, "wilcoxon_p_holm", holm(out.wilcoxon_p))
    return out


# Pre-specified tests: (family, Claude variant, comparison model, metric)
PRIMARY = [("primary", LLM, "Sticky Q-learning", "nll"), ("primary", LLM, "Q-learning", "nll")]
SECONDARY = [("secondary", v, b, m) for b in ["Uniform", "WSLS"]
             for v, m in [(LLM, "nll"), (LLM_CAL, "nll"), (LLM, "accuracy"), (LLM, "brier")]]


def hypothesis_tests(psums: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Paired per-participant differences (Claude variant - comparison model) for the
    pre-specified tests, in each sample. Wilcoxon p-values are Holm-adjusted within each
    family (2 primary, 8 secondary) and sample; the pooled sample gets CIs only, because it
    re-uses the pilot participants."""
    rows = []
    for sample, psum in psums.items():
        for family, variant, base, metric in PRIMARY + SECONDARY:
            wide = psum.pivot(index="participant", columns="model", values=metric)
            diff = (wide[variant] - wide[base]).to_numpy()
            lo, hi = bootstrap_mean_ci(diff)
            p = np.nan
            if sample != "Pooled":
                p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            better = diff > 0 if HIGHER_IS_BETTER[metric] else diff < 0
            rows.append({"sample": sample, "family": family, "claude": variant,
                         "comparison": base, "metric": metric, "n": len(diff),
                         "mean_diff": diff.mean(), "ci_low": lo, "ci_high": hi,
                         "wilcoxon_p": p, "n_claude_better": int(better.sum())})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for (sample, family), g in out.groupby(["sample", "family"]):
        if sample != "Pooled":
            out.loc[g.index, "p_holm"] = holm(g.wilcoxon_p)
    return out


# Exploratory family (added after the confirmatory run): (contrast, A, B, metric); A - B
EXPLORATORY_TESTS = [
    (contrast, a, b, metric)
    for contrast, a, b in [("Model scale", SONNET_LOW, LLM), ("Effort", SONNET_HIGH, SONNET_LOW)]
    for metric in ["nll", "nll_calibrated", "accuracy"]
]


def exploratory_tests(psum: pd.DataFrame) -> pd.DataFrame:
    """Paired per-participant differences for the exploratory family (6 tests), bootstrap
    95% CIs over participants, Wilcoxon p-values Holm-adjusted across the 6 tests."""
    rows = []
    for contrast, a, b, metric in EXPLORATORY_TESTS:
        col, (ma, mb) = metric, (a, b)
        if metric == "nll_calibrated":
            col, ma, mb = "nll", calibrated_label(a), calibrated_label(b)
        wide = psum.pivot(index="participant", columns="model", values=col)
        diff = (wide[ma] - wide[mb]).to_numpy()
        lo, hi = bootstrap_mean_ci(diff)
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        better = diff > 0 if HIGHER_IS_BETTER[col] else diff < 0
        rows.append({"contrast": contrast, "a": a, "b": b, "metric": metric, "n": len(diff),
                     "mean_diff": diff.mean(), "ci_low": lo, "ci_high": hi,
                     "wilcoxon_p": float(p), "n_a_better": int(better.sum())})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.wilcoxon_p)
    return out


def win_counts(psum: pd.DataFrame) -> pd.Series:
    wide = psum.pivot(index="participant", columns="model", values="nll")
    best = wide.idxmin(axis=1)
    return best.value_counts().reindex(wide.columns, fill_value=0)


def wsls_signatures(pred: pd.DataFrame, order: list[str] | None = None) -> pd.DataFrame:
    """Win-stay and lose-shift rates on evaluation trials: empirical for humans, and
    implied by each model's predicted probability of repeating the previous choice.
    Pooled over trials; 95% CI by bootstrap over participants."""
    rows = []
    pred = pred.dropna(subset=["prev_win"])
    base = pred[pred.model == pred.model.iloc[0]]
    sources = [("Human", base, "human_stay")] + [
        (m, pred[pred.model == m], "p_stay") for m in (order or MODEL_ORDER)
        if m in pred.model.unique()]
    for name, d, col in sources:
        for cond, win in [("win-stay", True), ("lose-shift", False)]:
            sub = d[d.prev_win == win]
            vals = sub[col] if win else 1 - sub[col]
            per = vals.groupby(sub.participant).agg(["sum", "count"])
            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, len(per), size=(N_BOOT, len(per)))
            s, c = per["sum"].to_numpy(), per["count"].to_numpy()
            boots = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
            rows.append({"source": name, "measure": cond, "rate": vals.mean(),
                         "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5),
                         "n_trials": len(sub)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_model_nll(msum: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(msum))
    err = np.vstack([msum.mean_nll - msum.nll_ci_low, msum.nll_ci_high - msum.mean_nll])
    ax.bar(x, msum.mean_nll, yerr=err, capsize=4, color=[COLORS[m] for m in msum.model],
           edgecolor="none", width=0.65)
    ax.set_xticks(x, msum.model, rotation=15, ha="right")
    ax.set_ylabel("Mean NLL per trial (lower is better)")
    ax.set_title("Out-of-sample NLL by model", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_participant_scatter(psum: pd.DataFrame, best_baseline: str, path: Path):
    wide = psum.pivot(index="participant", columns="model", values="nll")
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    lim = [0, max(wide[[LLM, best_baseline]].max().max() * 1.08, 0.1)]
    ax.plot(lim, lim, color="#999999", linestyle="--", linewidth=1, label="y = x")
    ax.scatter(wide[best_baseline], wide[LLM], color=COLORS[LLM], s=36, zorder=3,
               edgecolor="white", linewidth=0.6)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f"{best_baseline}: mean NLL")
    ax.set_ylabel(f"{LLM}: mean NLL")
    ax.set_title("Per-participant NLL", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_wsls(sig: pd.DataFrame, path: Path):
    sources = list(dict.fromkeys(sig.source))
    measures = ["win-stay", "lose-shift"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.8 / len(sources)
    for i, s in enumerate(sources):
        d = sig[sig.source == s].set_index("measure").loc[measures]
        xs = np.arange(len(measures)) + (i - (len(sources) - 1) / 2) * w
        err = np.vstack([d.rate - d.ci_low, d.ci_high - d.rate])
        ax.bar(xs, d.rate, width=w, yerr=err, capsize=2, color=COLORS[s], label=s,
               edgecolor="none")
    ax.set_xticks(range(len(measures)), ["P(stay | win)", "P(shift | loss)"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate on evaluation trials")
    ax.set_title("Win-stay and lose-shift rates", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_model_nll_samples(summary: pd.DataFrame, path: Path):
    models = [m for m in MODEL_ORDER if m in summary.model.unique()]
    samples = ["Pilot", "Confirmatory", "Pooled"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    w = 0.26
    for i, smp in enumerate(samples):
        d = summary[summary["sample"] == smp].set_index("model").reindex(models)
        x = np.arange(len(models)) + (i - 1) * w
        err = np.vstack([d.mean_nll - d.nll_ci_low, d.nll_ci_high - d.mean_nll])
        n = int(d.n_participants.dropna().iloc[0])
        ax.bar(x, d.mean_nll, w, yerr=err, capsize=2, color=SAMPLE_COLORS[smp],
               edgecolor="none", label=f"{smp} (n = {n})")
    ax.axhline(np.log(4), color="#999999", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(models)),
                  [m.replace(" (Haiku, calibrated)", "\n(calibrated)") for m in models],
                  fontsize=8.5)
    ax.set_ylabel("Mean NLL per trial (lower is better)")
    ax.set_title("Out-of-sample NLL by model", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_participant_scatter_samples(pilot: pd.DataFrame, conf: pd.DataFrame, path: Path,
                                    baseline: str = "Sticky Q-learning"):
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    hi = 0
    for psum, kw in [(pilot, dict(facecolor="none", edgecolor="#999999", label="Pilot")),
                     (conf, dict(color=COLORS[LLM], edgecolor="white", label="Confirmatory"))]:
        wide = psum.pivot(index="participant", columns="model", values="nll")
        ax.scatter(wide[baseline], wide[LLM], s=30, linewidth=0.8, zorder=3, **kw)
        hi = max(hi, wide[[baseline, LLM]].max().max())
    lim = [0, hi * 1.08]
    ax.plot(lim, lim, color="#999999", linestyle="--", linewidth=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f"{baseline}: mean NLL")
    ax.set_ylabel(f"{LLM}: mean NLL")
    ax.set_title("Per-participant NLL", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_recency(rec: pd.DataFrame, path: Path):
    r = rec.set_index("quantity")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    labels = ["Cumulative mean", "Recency (Q-value)"]
    for i, (who, color) in enumerate([("human", COLORS["Human"]), ("claude", COLORS[LLM])]):
        q = [f"{who}_beta_cum", f"{who}_beta_rec"]
        x = np.arange(2) + (i - 0.5) * 0.35
        est = r.loc[q, "estimate"]
        err = np.vstack([est - r.loc[q, "ci_low"], r.loc[q, "ci_high"] - est])
        ax.bar(x, est, 0.35, yerr=err, capsize=3, color=color, edgecolor="none",
               label="Humans (actual choices)" if who == "human" else "Claude (predicted probabilities)")
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_xticks(range(2), labels)
    ax.set_ylabel("Conditional-logit weight (per SD)")
    ax.set_title("Recency vs cumulative value weights", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_error_analysis(err: pd.DataFrame, stats: dict, path: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(err.repeat_rate, err.claude_minus_sticky_nll, s=30, color=COLORS[LLM],
               edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(0, color="#999999", linestyle="--", linewidth=1)
    ax.set_xlabel("Participant's repeat rate in the evaluation window")
    ax.set_ylabel("Claude NLL − sticky Q-learning NLL")
    ax.set_title("Where Claude loses most", fontsize=11)
    ax.text(0.02, 0.97, f"Spearman ρ = {stats['spearman_rho']:.2f} "
            f"[{stats['ci_low']:.2f}, {stats['ci_high']:.2f}]",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_exploratory_models(msum: pd.DataFrame, path: Path):
    """Raw and calibrated NLL for every model on the exploratory subsample."""
    base = ["Uniform", "WSLS", "Q-learning", "Sticky Q-learning"]
    labels = base + EXPLORATORY_LLMS
    d = msum.set_index("model")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, m in enumerate(labels):
        r = d.loc[m]
        ax.bar(i, r.mean_nll, 0.6, color=COLORS[m], edgecolor="none",
               yerr=[[r.mean_nll - r.nll_ci_low], [r.nll_ci_high - r.mean_nll]], capsize=3)
        if m in EXPLORATORY_LLMS:
            c = d.loc[calibrated_label(m)]
            ax.errorbar(i + 0.38, c.mean_nll, yerr=[[c.mean_nll - c.nll_ci_low],
                        [c.nll_ci_high - c.mean_nll]], fmt="D", color="black", markersize=4,
                        capsize=2, label="Calibrated (LOPO temperature)" if m == LLM else None)
    ax.axhline(np.log(4), color="#999999", linestyle="--", linewidth=1)
    short = [m.replace("Claude (", "").replace(")", "").replace("Sonnet, effort", "Sonnet\neffort")
             for m in labels]
    ax.set_xticks(range(len(labels)), short, fontsize=8.5)
    ax.set_ylabel("Mean NLL per trial (lower is better)")
    ax.set_title("Model comparison (exploratory)", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
