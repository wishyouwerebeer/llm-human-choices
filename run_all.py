"""Reproduce the full pipeline: data -> baselines -> Claude predictions -> analysis -> figures.

    python run_all.py               # everything (Claude responses come from the cache when present)
    python run_all.py --cost-check  # Claude on the first 2 confirmatory participants, report call stats
    python run_all.py --cost-check-effort high  # Sonnet at one effort level on 2 participants
    python run_all.py --workers 1   # sequential Claude calls (default: 2 in parallel)

Samples: the exploratory pilot (20 participants, seed 42; outputs in results/*.csv) and the
pre-specified confirmatory sample (60 fresh participants, seed 43; results/confirmatory/).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import analysis as A
from src import diagnostics as D
from src.claude_predictor import (CACHE_DIR, ClaudePredictor, UsageLimitReached, build_prompt,
                                  cache_key)
from src.data import N_EVAL, eligible_participants, sample_confirmatory, sample_participants
from src.models import MODELS, cumulative_means, fit_model, is_win, q_values, uniform_probs

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


# Exploratory model comparison (added after the confirmatory run): Sonnet at two effort levels
EXPLORATORY_CONDITIONS = [(A.SONNET_LOW, "sonnet", "low"), (A.SONNET_HIGH, "sonnet", "high")]
# Effort max was pre-registered and passed its 2-participant cost check (~4,000 thinking tokens
# per call), but its full run was postponed because of subscription usage limits.
COST_CHECK_LABELS = {"low": A.SONNET_LOW, "high": A.SONNET_HIGH, "max": A.SONNET_MAX}
N_EXPLORATORY = 30  # first 30 of the 60 confirmatory participants


def run_claude(participants, workers: int, model: str = "haiku", effort: str | None = None):
    predictor = ClaudePredictor(model=model, effort=effort)
    jobs = [(p, t) for p in participants for t in p.eval_indices]
    out = {}

    def task(job):
        p, t = job
        probs, rec = predictor.predict(p.data, t)
        return (p.pid, t), probs, rec

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (key, probs, rec) in enumerate(ex.map(task, jobs), 1):
                out[key] = (probs, rec)
                if i % 10 == 0 or i == len(jobs):
                    print(f"  Claude predictions: {i}/{len(jobs)}", flush=True)
    except UsageLimitReached as e:
        print("\nUsage limit reached; progress is saved in .cache/claude/. "
              "Re-run the same command after the limit resets to resume.\n"
              f"CLI message: {e}", file=sys.stderr)
        sys.exit(2)
    return out, predictor


def predictions_table(participants, claude_out):
    rows, params = [], []
    for p in participants:
        c = np.array([p.data.options.index(x) for x in p.data.choices])
        r = np.array(p.data.rewards)
        k = len(p.data.options)
        prob_mats = {"Uniform": uniform_probs(c, r, k)}
        for name, spec in MODELS.items():
            theta, fit_nll = fit_model(spec, c, r, k, fit_end=p.split)
            prob_mats[name] = spec.forward(theta, c, r, k)
            params.append({"participant": p.pid, "model": name, "fit_nll_sum": fit_nll,
                           "n_fit_trials": p.split,
                           **dict(zip(spec.param_names, map(float, theta)))})
        if claude_out is not None:
            prob_mats[A.LLM] = np.full((len(c), k), np.nan)
            for t in p.eval_indices:
                prob_mats[A.LLM][t] = claude_out[(p.pid, t)][0]
        for t in p.eval_indices:
            for name, P in prob_mats.items():
                probs = P[t]
                rows.append({
                    "participant": p.pid, "trial": t + 1, "model": name,
                    "choice": p.data.choices[t], "prev_choice": p.data.choices[t - 1],
                    "prev_win": is_win(r, t - 1), "human_stay": float(c[t] == c[t - 1]),
                    "p_choice": probs[c[t]], "p_stay": probs[c[t - 1]],
                    "probs": json.dumps(dict(zip(p.data.options, np.round(probs, 6).tolist()))),
                    **A.trial_metrics(probs, c[t]),
                })
    return pd.DataFrame(rows), pd.DataFrame(params)


def llm_rows(participants, claude_out, label: str) -> pd.DataFrame:
    """Per-trial rows (same columns as predictions_table) for one LLM condition."""
    rows = []
    for p in participants:
        c = np.array([p.data.options.index(x) for x in p.data.choices])
        r = np.array(p.data.rewards)
        for t in p.eval_indices:
            probs = claude_out[(p.pid, t)][0]
            rows.append({
                "participant": p.pid, "trial": t + 1, "model": label,
                "choice": p.data.choices[t], "prev_choice": p.data.choices[t - 1],
                "prev_win": is_win(r, t - 1), "human_stay": float(c[t] == c[t - 1]),
                "p_choice": probs[c[t]], "p_stay": probs[c[t - 1]],
                "probs": json.dumps(dict(zip(p.data.options, np.round(probs, 6).tolist()))),
                **A.trial_metrics(probs, c[t]),
            })
    return pd.DataFrame(rows)


def run_exploratory(confirmatory, conf_pred, conf_params, workers):
    """Exploratory model comparison on the first 30 confirmatory participants: Haiku (default
    settings, from the confirmatory run) vs Sonnet at --effort low and --effort max."""
    EXP = RESULTS / "exploratory"
    EXP.mkdir(parents=True, exist_ok=True)
    sub_parts = confirmatory[:N_EXPLORATORY]
    ids = {p.pid for p in sub_parts}
    pred = conf_pred[conf_pred.participant.isin(ids)].copy()
    reports = {}
    for label, model, effort in EXPLORATORY_CONDITIONS:
        print(f"Exploratory: {label} on {len(sub_parts)} participants")
        out, predictor = run_claude(sub_parts, workers, model=model, effort=effort)
        pred = pd.concat([pred, llm_rows(sub_parts, out, label)], ignore_index=True)
        reports[label] = claude_report(predictor, out, len(sub_parts))
    # Haiku's call records for the same 30 participants (already cached by the confirmatory run)
    haiku_recs = {(p.pid, t): (None, json.loads((CACHE_DIR / f"{cache_key('haiku', build_prompt(p.data, t))}.json").read_text()))
                  for p in sub_parts for t in p.eval_indices}
    reports[A.LLM] = claude_report(ClaudePredictor(), haiku_recs, len(sub_parts))
    (EXP / "claude_run_reports.json").write_text(json.dumps(reports, indent=2))

    temps = {}
    for llm in A.EXPLORATORY_LLMS:
        pred, temps[llm] = with_calibrated_claude(pred, llm, A.calibrated_label(llm))
    pred.to_csv(EXP / "predictions.csv", index=False)
    psum = A.participant_summary(pred)
    psum.to_csv(EXP / "participant_summary.csv", index=False)
    msum = A.model_summary(psum, order=A.EXPLORATORY_ORDER)
    msum.to_csv(EXP / "model_summary.csv", index=False)
    A.wsls_signatures(pred, order=A.EXPLORATORY_ORDER).to_csv(EXP / "wsls_signatures.csv",
                                                             index=False)
    tests = A.exploratory_tests(psum)
    tests.to_csv(EXP / "comparison_tests.csv", index=False)
    pd.DataFrame([{"condition": k, "mean_T": np.mean(list(v.values())),
                   "min_T": min(v.values()), "max_T": max(v.values())}
                  for k, v in temps.items()]).to_csv(EXP / "calibration_temperatures.csv",
                                                     index=False)
    rec_rows = []
    params = conf_params[conf_params.participant.isin(ids)]
    for llm in A.EXPLORATORY_LLMS:
        X, H, C, G, corr = recency_design(sub_parts, params, pred, llm)
        for k, (est, lo, hi) in D.recency_analysis(X, H, C, G).items():
            rec_rows.append({"condition": llm, "quantity": k, "estimate": est,
                             "ci_low": lo, "ci_high": hi, "predictor_correlation": corr})
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(EXP / "recency_logit.csv", index=False)
    A.fig_exploratory_models(msum, FIGURES / "fig6_model_comparison.png")
    return msum, tests, rec, reports, temps


def claude_report(predictor, claude_out, n_participants):
    recs = [rec for _, rec in claude_out.values()]
    secs = [a["wall_seconds"] for rec in recs for a in rec["attempts"]]
    think = [((a.get("usage") or {}).get("output_tokens_details") or {}).get("thinking_tokens", 0)
             for rec in recs for a in rec["attempts"]]
    usage = [a["usage"] or {} for rec in recs for a in rec["attempts"]]
    tok_in = sum(u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
                 + u.get("cache_read_input_tokens", 0) for u in usage)
    tok_out = sum(u.get("output_tokens", 0) for u in usage)
    models = sorted({m for rec in recs for m in rec["reported_models"]})
    return {
        "model_alias": predictor.model, "reported_models": models,
        "n_participants": n_participants, "n_predictions": len(recs),
        "n_cli_calls_total": len(secs),
        "n_cli_calls_this_run": predictor.stats["calls"],
        "cache_hits_this_run": predictor.stats["cache_hits"],
        "n_malformed_retries": sum(len(rec["attempts"]) - 1 for rec in recs),
        "n_parse_failures": sum(rec["parse_failure"] for rec in recs),
        "mean_seconds_per_call": float(np.mean(secs)) if secs else None,
        "total_input_tokens": tok_in, "total_output_tokens": tok_out,
        "total_thinking_tokens": int(sum(think)),
        "mean_output_tokens_per_call": tok_out / len(secs) if secs else None,
        "mean_thinking_tokens_per_call": float(np.mean(think)) if think else None,
        "calls_with_thinking": int(sum(t > 0 for t in think)),
        "effort": predictor.effort,
    }


def _baselines_one(p):
    return predictions_table([p], None)


def baselines_all(participants):
    """Cognitive models only (no Claude) for many participants, in parallel."""
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(_baselines_one, participants, chunksize=8))
    return (pd.concat([a for a, _ in parts], ignore_index=True),
            pd.concat([b for _, b in parts], ignore_index=True))


def with_calibrated_claude(pred: pd.DataFrame, llm: str = A.LLM,
                           cal_label: str = A.LLM_CAL) -> tuple[pd.DataFrame, dict]:
    """Append leave-one-participant-out temperature-calibrated rows for one LLM condition."""
    c = pred[pred.model == llm].reset_index(drop=True)
    opts = [list(json.loads(s)) for s in c.probs]
    P = np.array([list(json.loads(s).values()) for s in c.probs])
    y = np.array([o.index(ch) for o, ch in zip(opts, c.choice)])
    Pc, temps = D.loo_calibrate(P, y, c.participant.astype(str).to_numpy())
    cal = c.copy()
    cal["model"] = cal_label
    prev = np.array([o.index(ch) for o, ch in zip(opts, c.prev_choice)])
    cal["p_choice"] = Pc[np.arange(len(y)), y]
    cal["p_stay"] = Pc[np.arange(len(y)), prev]
    cal["probs"] = [json.dumps(dict(zip(o, np.round(p, 6).tolist()))) for o, p in zip(opts, Pc)]
    m = [A.trial_metrics(p, yy) for p, yy in zip(Pc, y)]
    for key in ("nll", "accuracy", "brier"):
        cal[key] = [d[key] for d in m]
    return pd.concat([pred, cal], ignore_index=True), temps


def recency_design(participants, params: pd.DataFrame, pred: pd.DataFrame, llm: str = A.LLM):
    """Per evaluation trial: X = [cumulative mean, Q-learning value] per option (scaled
    units, 0.5 fallback), human one-hot target, Claude probability target."""
    alpha = params[params.model == "Q-learning"].set_index("participant").alpha
    cl = pred[pred.model == llm].set_index(["participant", "trial"]).probs
    X, H, C, G = [], [], [], []
    for p in participants:
        c = np.array([p.data.options.index(x) for x in p.data.choices])
        r = np.array(p.data.rewards)
        cum = cumulative_means(c, r, 4)
        q = q_values([alpha[p.pid]], c, r, 4)
        for t in p.eval_indices:
            X.append(np.stack([cum[t], q[t]], axis=1))
            H.append(np.eye(4)[c[t]])
            C.append(list(json.loads(cl[(p.pid, t + 1)]).values()))
            G.append(p.pid)
    X = np.array(X)
    flat = X.reshape(-1, 2)
    corr = float(np.corrcoef(flat[:, 0], flat[:, 1])[0, 1])
    X = (X - flat.mean(0)) / flat.std(0)
    return X, np.array(H), np.array(C), np.array(G), corr


def sample_tables(pred: pd.DataFrame, sample: str):
    psum = A.participant_summary(pred)
    msum = A.model_summary(psum)
    msum.insert(0, "sample", sample)
    msum.insert(1, "n_participants", psum.participant.nunique())
    return psum, msum


def write_pilot_outputs(pred, params, report):
    """Exploratory pilot: identical files to the original analysis."""
    psum = A.participant_summary(pred)
    msum = A.model_summary(psum)
    stats = pd.concat([A.paired_stats(psum, metric=m) for m in ["nll", "brier", "accuracy"]],
                      ignore_index=True)
    pred.to_csv(RESULTS / "predictions.csv", index=False)
    psum.to_csv(RESULTS / "participant_summary.csv", index=False)
    msum.to_csv(RESULTS / "model_summary.csv", index=False)
    stats.to_csv(RESULTS / "paired_stats.csv", index=False)
    params.to_csv(RESULTS / "fitted_parameters.csv", index=False)
    A.wsls_signatures(pred).to_csv(RESULTS / "wsls_signatures.csv", index=False)
    A.win_counts(psum).rename("n_best").to_csv(RESULTS / "win_counts.csv")
    (RESULTS / "claude_run_report.json").write_text(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-check", action="store_true",
                    help="Claude on the first 2 confirmatory participants; report call stats")
    ap.add_argument("--cost-check-effort", choices=["low", "high", "max"],
                    help="Sonnet at this effort on the first 2 confirmatory participants")
    ap.add_argument("--workers", type=int, default=2, choices=[1, 2])
    args = ap.parse_args()
    pd.set_option("display.width", 160)
    CONF = RESULTS / "confirmatory"
    CONF.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    confirmatory = sample_confirmatory()
    if args.cost_check_effort:
        sub = confirmatory[:2]
        label = COST_CHECK_LABELS[args.cost_check_effort]
        print(f"Cost check {label}: participants {[p.pid for p in sub]}", flush=True)
        t0 = time.time()
        out, predictor = run_claude(sub, args.workers, model="sonnet", effort=args.cost_check_effort)
        report = {**claude_report(predictor, out, len(sub)), "wall_clock_seconds": time.time() - t0}
        print(json.dumps(report, indent=2))
        path = RESULTS / "exploratory" / "cost_check_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        reports = json.loads(path.read_text()) if path.exists() else {}
        if report["n_cli_calls_this_run"] > 0 or label not in reports:  # keep first-run timings
            reports[label] = report
        path.write_text(json.dumps(reports, indent=2))
        return
    if args.cost_check:
        sub = confirmatory[:2]
        print(f"Cost check: participants {[p.pid for p in sub]}; {N_EVAL} evaluation trials each")
        out, predictor = run_claude(sub, args.workers)
        report = claude_report(predictor, out, len(sub))
        print(json.dumps(report, indent=2))
        (CONF / "cost_check_report.json").write_text(json.dumps(report, indent=2))
        return

    # 1. Exploratory pilot (20 participants, seed 42)
    pilot = sample_participants()
    print(f"Pilot: {len(pilot)} participants")
    pilot_out, pilot_predictor = run_claude(pilot, args.workers)
    pilot_pred, pilot_params = predictions_table(pilot, pilot_out)
    write_pilot_outputs(pilot_pred, pilot_params,
                        claude_report(pilot_predictor, pilot_out, len(pilot)))

    # 2. Cognitive models on all eligible participants (no Claude calls)
    eligible = eligible_participants()
    print(f"Cognitive models on all {len(eligible)} eligible participants ...", flush=True)
    all_pred, all_params = baselines_all(eligible)
    all_psum, all_msum = sample_tables(all_pred, "All eligible")
    all_psum.to_csv(RESULTS / "all_eligible_participant_summary.csv", index=False)
    all_params.to_csv(RESULTS / "all_eligible_fitted_parameters.csv", index=False)

    # 3. Confirmatory sample (60 fresh participants, seed 43)
    print(f"Confirmatory: {len(confirmatory)} participants")
    conf_out, conf_predictor = run_claude(confirmatory, args.workers)
    conf_pred, conf_params = predictions_table(confirmatory, conf_out)
    conf_report = claude_report(conf_predictor, conf_out, len(confirmatory))
    conf_pred.to_csv(CONF / "predictions.csv", index=False)
    conf_params.to_csv(CONF / "fitted_parameters.csv", index=False)
    (CONF / "claude_run_report.json").write_text(json.dumps(conf_report, indent=2))
    conf_ids = {p.pid for p in confirmatory}
    matched = all_psum[all_psum.participant.isin(conf_ids)]
    _, matched_msum = sample_tables(all_pred[all_pred.participant.isin(conf_ids)],
                                    "Matched 60 (from all-eligible fits)")

    # 4. Calibration and per-sample summaries (pilot / confirmatory / pooled)
    pooled_pred = pd.concat([pilot_pred, conf_pred], ignore_index=True)
    samples, temps = {}, {}
    for name, pr in [("Pilot", pilot_pred), ("Confirmatory", conf_pred), ("Pooled", pooled_pred)]:
        pr_cal, temps[name] = with_calibrated_claude(pr)
        samples[name] = (pr_cal, *sample_tables(pr_cal, name))
    summary = pd.concat([samples[n][2] for n in samples] + [all_msum, matched_msum],
                        ignore_index=True)
    summary.to_csv(RESULTS / "model_summary_by_sample.csv", index=False)
    samples["Confirmatory"][1].to_csv(CONF / "participant_summary.csv", index=False)
    pd.DataFrame([{"sample": n, "mean_T": np.mean(list(t.values())),
                   "min_T": min(t.values()), "max_T": max(t.values())}
                  for n, t in temps.items()]).to_csv(RESULTS / "calibration_temperatures.csv",
                                                     index=False)
    assert np.allclose(matched.groupby("model").nll.mean().sort_index(),
                       samples["Confirmatory"][1][samples["Confirmatory"][1].model.isin(
                           matched.model.unique())].groupby("model").nll.mean().sort_index())

    # 5. Pre-specified hypothesis tests
    tests = A.hypothesis_tests({n: samples[n][1] for n in samples})
    tests.to_csv(RESULTS / "hypothesis_tests.csv", index=False)

    # 6. Recency vs cumulative conditional logit (confirmatory; pooled for precision)
    rec_rows = []
    for name, parts, params, pr in [
            ("Confirmatory", confirmatory, conf_params, conf_pred),
            ("Pooled", pilot + confirmatory, pd.concat([pilot_params, conf_params]), pooled_pred)]:
        X, H, C, G, corr = recency_design(parts, params, pr)
        res = D.recency_analysis(X, H, C, G)
        for k, (est, lo, hi) in res.items():
            rec_rows.append({"sample": name, "quantity": k, "estimate": est,
                             "ci_low": lo, "ci_high": hi, "predictor_correlation": corr})
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(RESULTS / "recency_logit.csv", index=False)
    conf_rho = rec[(rec["sample"] == "Confirmatory") & (rec.quantity == "diff_rho")].iloc[0]
    rec_verdict = D.verdict(conf_rho.ci_low, conf_rho.ci_high)

    # 7. Error analysis on the confirmatory 60
    cpsum = samples["Confirmatory"][1]
    wide = cpsum.pivot(index="participant", columns="model", values="nll")
    repeat = conf_pred[conf_pred.model == "Uniform"].groupby("participant").human_stay.mean()
    err = pd.DataFrame({"repeat_rate": repeat,
                        "claude_minus_sticky_nll": wide[A.LLM] - wide["Sticky Q-learning"]})
    err.to_csv(CONF / "error_analysis.csv")
    rho, lo, hi, p_sp = D.spearman_boot(err.repeat_rate.to_numpy(),
                                        err.claude_minus_sticky_nll.to_numpy())
    err_stats = {"spearman_rho": rho, "ci_low": lo, "ci_high": hi, "p": p_sp, "n": len(err)}
    (CONF / "error_analysis_spearman.json").write_text(json.dumps(err_stats, indent=2))

    # 8. Figures
    A.fig_model_nll_samples(summary, FIGURES / "fig1_model_nll.png")
    A.fig_participant_scatter_samples(samples["Pilot"][1], cpsum,
                                      FIGURES / "fig2_participant_scatter.png")
    A.fig_wsls(A.wsls_signatures(conf_pred), FIGURES / "fig3_wsls_behavior.png")
    A.fig_recency(rec[rec["sample"] == "Confirmatory"], FIGURES / "fig4_recency_logit.png")
    A.fig_error_analysis(err, err_stats, FIGURES / "fig5_error_analysis.png")

    print("\nModel summary by sample:\n", summary.round(3).to_string(index=False))
    print("\nHypothesis tests:\n", tests.round(4).to_string(index=False))
    print("\nCalibration temperatures:\n",
          pd.read_csv(RESULTS / "calibration_temperatures.csv").round(3).to_string(index=False))
    print("\nRecency vs cumulative logit:\n", rec.round(3).to_string(index=False))
    print(f"Verdict (confirmatory, diff_rho CI): {rec_verdict}")
    print("\nError analysis (confirmatory):", json.dumps(err_stats))
    print("\nConfirmatory Claude run report:\n", json.dumps(conf_report, indent=2))

    # 9. Exploratory model comparison (added after the confirmatory run)
    e_msum, e_tests, e_rec, e_reports, e_temps = run_exploratory(
        confirmatory, conf_pred, conf_params, args.workers)
    print("\n=== EXPLORATORY model comparison (first 30 confirmatory participants) ===")
    print(e_msum.round(3).to_string(index=False))
    print("\nPaired comparisons (Holm within the exploratory family):\n",
          e_tests.round(4).to_string(index=False))
    print("\nToken use per condition:")
    for k, r in e_reports.items():
        print(f"  {k:22s} calls={r['n_cli_calls_total']:5d} s/call={r['mean_seconds_per_call']:.2f} "
              f"mean_out={r['mean_output_tokens_per_call']:.1f} mean_thinking={r['mean_thinking_tokens_per_call']:.1f} "
              f"calls_with_thinking={r['calls_with_thinking']} parse_failures={r['n_parse_failures']}")
    print("\nRecency logit per condition:\n",
          e_rec[e_rec.quantity.isin(["claude_rho", "diff_rho", "claude_beta_cum", "claude_beta_rec"])]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
