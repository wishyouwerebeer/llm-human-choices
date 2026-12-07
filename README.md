# Can a general-purpose LLM predict human choices in a restless bandit?

This project tests whether an off-the-shelf large language model, prompted zero-shot with a
participant's task instructions and trial-by-trial history, predicts that participant's next
choice better than classic reinforcement-learning models. Following the model-comparison setup
of Binz et al. (2025), "A foundation model to predict and capture human cognition" (*Nature*),
which introduced the Psych-101 dataset and the Centaur model, it compares the LLM with
cognitive models on held-out human choices in a single Psych-101 task. Unlike Centaur, the LLM
here is not fine-tuned on Psych-101, and it is scored on probabilities it states in text rather
than on the likelihoods it assigns to choice tokens.

## Summary

Claude Haiku (`claude-haiku-5-5`) was used zero-shot and asked to state next-choice
probabilities on the four-armed restless bandit `bahrami2020four` from Psych-101. The study ran
in two stages:
- an exploratory pilot of 20 participants;
- a pre-specified confirmatory sample of 60 fresh participants (1,200 evaluation trials).

In the confirmatory sample, the mean NLL of the human choices was:

| Model | Mean NLL |
|---|---|
| Sticky Q-learning | 0.882 |
| Q-learning | 1.000 |
| Win-stay / lose-shift (WSLS) | 1.219 |
| Uniform | 1.386 |
| Claude | 1.449 |

**Primary result.** Both Q-learning models predicted significantly better than Claude (Holm-adjusted Wilcoxon p < 10⁻⁶ for each).

**Claude vs uniform.** Claude's raw NLL was not significantly different from uniform (p_Holm = 0.23). After cross-validated temperature scaling (T ≈ 2.4), Claude's NLL fell to 1.287. That is significantly better than uniform (p_Holm = 0.010), though still worse than every cognitive model. So Claude's stated probabilities do carry some information, but they are strongly overconfident.

**What Claude tracks.** Claude's predictions tracked an option's *cumulative* mean reward, whereas humans' choices tracked *recency-weighted* value. The pre-specified hypothesis that Claude weights cumulative history more than humans do is supported.

**Where Claude loses most.** Its losses relative to sticky Q-learning are largest for participants who repeat their choices most often.

These confirmatory results apply to zero-shot stated probabilities from one small model. They do not speak to fine-tuned models such as Centaur, or to token-likelihood scoring.

**Exploratory follow-up (not pre-registered as a confirmatory test).** On the first 30 of the
confirmatory participants, Claude Sonnet (`claude-sonnet-5-5`) was run with the same prompt.
- Sonnet at effort `low` (mean 7 thinking tokens per call) reached a mean NLL of 0.743, against
  1.579 for Haiku on the same trials (paired Δ −0.84, p_Holm < 10⁻⁵).
- Raising Sonnet's effort to `high` (mean 77 thinking tokens per call) gave a small further gain,
  to 0.696 (Δ −0.05, p_Holm < 10⁻⁴).
- Descriptively, both Sonnet conditions match or slightly beat sticky Q-learning (0.822) on
  these participants.
- Sonnet's predictions weight recency-weighted value much as humans do, unlike Haiku's.

The failure in the confirmatory study therefore looks specific to the smaller model, not
inherent to zero-shot stated probabilities. See
[the exploratory section](#exploratory-model-comparison-added-after-the-confirmatory-run).

## Confirmatory study: pre-specified plan

The 20 participants above form an exploratory pilot. The plan below was written before any
confirmatory Claude prediction was made. The prompt, model, split, metrics and parser are
unchanged from the pilot.

**Sample.** 60 fresh participants, drawn with seed 43 from the 759 eligible participants
(at least 140 trials) who are not in the pilot. The pilot is not pooled into the primary tests.

**Sample size.** N is set for precision, not power. Powering from a pilot's effect size is
unreliable, because a 20-participant estimate of the effect is itself very noisy. The pilot's
variance components for the per-trial NLL difference between Claude and uniform are:
- within-participant variance about 0.563;
- between-participant variance about 0.072;
- k = 20 evaluation trials per participant.

With N = 60, the standard error is √(0.072/60 + 0.563/(20·60)) ≈ 0.041. That gives a 95% CI
half-width of about ±0.08 NLL for Claude vs uniform, compared with ±0.14 in the pilot.

**Primary hypotheses.** Claude is compared with sticky Q-learning, and with Q-learning, on
mean NLL. Each comparison uses a paired Wilcoxon signed-rank test over participants, with Holm
correction across the two tests, and a 95% bootstrap CI over participants.

**Secondary hypotheses.** Claude is compared with uniform, and with WSLS, on four measures:
raw NLL, temperature-calibrated NLL, accuracy and Brier score. These are 8 tests, with Holm
correction across all 8. For calibration, a single temperature T is fitted by
leave-one-participant-out cross-validation:
- clip Claude's probabilities at 1e-6;
- raise each to the power 1/T;
- renormalise.

Comparing raw and calibrated NLL separates overconfidence from weak prediction.

**Reporting.** Results are reported in three columns:
- *Pilot* (n = 20): exploratory.
- *Confirmatory* (n = 60): the primary p-values come from this column.
- *Pooled* (n = 80): estimates and CIs only, with no p-values.

**Recency vs cumulative value (secondary, no new calls).** For each evaluation trial and
option, there are two predictors, both standardised:
- the option's cumulative mean past reward;
- the participant's fitted Q-learning value.

Options not yet chosen get the value 0.5 (50 points, the same as Q₀). A pooled conditional
logit is fitted twice. One fit uses the humans' choices; the other uses Claude's full
probability vectors as soft targets with a cross-entropy loss. CIs come from a bootstrap that
resamples participants.

Claude's probabilities are flatter than one-hot choices, so its coefficients shrink overall.
The comparison therefore uses the scale-free share ρ = β_cum / (|β_cum| + |β_rec|). "Claude
weights cumulative history more than humans do" is:
- *supported* if the 95% CI of ρ_Claude − ρ_human on the confirmatory sample lies above 0;
- *rejected* if it lies below 0;
- *unclear* otherwise.

**Error analysis (secondary, no new calls).** On the confirmatory 60, the analysis computes
the Spearman correlation between each participant's repeat rate in the evaluation window and
the difference Claude NLL − sticky Q-learning NLL, with a bootstrap CI.

**Cognitive models on all participants.** The four cognitive models are also fitted and
evaluated on all 779 eligible participants. This needs no Claude calls.

## Data

The data come from [`marcelbinz/Psych-101`](https://huggingface.co/datasets/marcelbinz/Psych-101)
(Apache-2.0). Its public file `prompts_training.jsonl` contains 76 experiments, one row per
participant, with the human's choices enclosed in `<<…>>`. The task is `bahrami2020four`, a
four-armed restless bandit (Bahrami & Navajas, 2020; the paradigm of Daw et al., 2006). It has
869 participants and up to 150 trials each, with rewards of 1–98 points and drifting payoffs.
The option letters are randomised per participant:

```
You will be asked to repeatedly choose between four different options labeled L, G, O, and U.
You select an option by pressing the corresponding key on your keyboard.
Each time you select an option, you will get a different number of points.
Your goal is to win as many points as possible.

You press <<L>> and get 84.0 points.
...
```

I chose this task because it has a single scalar reward per trial and one continuous block, so
Q-learning is a well-specified baseline. Every trial line in all 869 transcripts matches one
regular expression. Psych-101 transcripts omit missed trials, so 779 participants with at least
140 of the 150 trials were treated as eligible. The payoff schedule appears to be shared
across participants: at a given trial and label position, rewards vary by only 3–8 points.

## Method

For each participant, the cognitive models are fitted on the first half of the trials
(`n // 2`, 70–75 trials). Every model is then evaluated on the same 20 trials, the first 20 of
the second half. Each model predicts a full distribution over the four options from the
earlier trials only.

| Model | Parameters | Description |
|---|---|---|
| Uniform | none | 1/4 for every option |
| WSLS | ε ∈ [0, 1] | `p = (1−ε)·rule + ε/4`. A "win" is a reward ≥ the previous trial's reward; after a loss, the shift probability is split equally among the other three options. |
| Q-learning | α ∈ [0, 1], β ∈ [0, 50] | Delta-rule update of the chosen option's value, softmax choice |
| Sticky Q-learning | α, β, κ ∈ [−5, 5] | Q-learning plus a perseveration bonus κ on the previous choice |
| Claude (Haiku) | none (zero-shot) | Stated next-choice probabilities, given the instructions and full history |

The Q-learning models divide rewards by 100 and start every option's value at Q₀ = 0.5, close
to the dataset's mean reward of 58.5 points. In the confirmatory sample, 4 of 120 Q-model fits
reached the β bound, 1 reached the κ bound, and 5 of 60 participants have α = 1 in Q-learning.

The models are fitted by maximum likelihood (L-BFGS-B from 10 random starts) and run forward
over the whole sequence, so learned values carry over into the evaluation trials. The fitted
parameters are in `fitted_parameters.csv` files, whose `fit_nll_sum` column is the summed NLL
over the fitting trials.

Each Claude prediction is one call to the Claude Code CLI on a subscription (no API key):

```
claude -p --model haiku --output-format json --max-turns 1 --tools "" \
       --strict-mcp-config --setting-sources "" --no-session-persistence \
       --system-prompt "<short task-neutral system prompt>"
```

The call runs from an empty temporary directory. The CLI does not expose a temperature
setting, so its default decoding settings were used. The prompt has three parts:
- the Psych-101 instructions;
- the participant's actual trials 1…t−1, rendered exactly as in Psych-101;
- a request for only a JSON object mapping each option label to a probability.

The full prompt is in [`src/claude_predictor.py`](src/claude_predictor.py).

The keys must be exactly the four labels. Values in [0, 1] are renormalised to sum to 1;
values summing to 95–105 are read as percentages; anything else is rejected and retried once.
If the retry also fails, the trial gets a uniform prediction and is logged as a parse failure.
Responses are cached by SHA-256 of model, system prompt and prompt. CLI and transport errors
are not cached, so they are retried on the next run. The prompt was frozen before any
outcome-based evaluation.

The metrics are:
- mean NLL (probabilities clipped to [1e-6, 1]; chance is ln 4 = 1.386), the primary metric;
- argmax accuracy with ties split evenly;
- multi-class Brier score.

Inference is at the participant level: paired differences, 95% bootstrap CIs over participants
(10,000 resamples) and Wilcoxon signed-rank tests with Holm correction.

## Results

**Prediction performance** (mean NLL [95% CI]; accuracy / Brier score in the second line of each cell):

| Model | Pilot (n = 20) | Confirmatory (n = 60) | Pooled (n = 80) | All eligible (n = 779) |
|---|---|---|---|---|
| Uniform | 1.386 [1.386, 1.386]<br>0.25 / 0.750 | 1.386 [1.386, 1.386]<br>0.25 / 0.750 | 1.386 [1.386, 1.386]<br>0.25 / 0.750 | 1.386 [1.386, 1.386]<br>0.25 / 0.750 |
| WSLS | 1.286 [1.243, 1.327]<br>0.42 / 0.684 | 1.219 [1.190, 1.247]<br>0.49 / 0.633 | 1.235 [1.211, 1.260]<br>0.47 / 0.646 | 1.262 [1.254, 1.270]<br>0.45 / 0.663 |
| Q-learning | 1.032 [0.844, 1.200]<br>0.63 / 0.556 | 1.000 [0.887, 1.112]<br>0.60 / 0.526 | 1.008 [0.911, 1.103]<br>0.61 / 0.534 | 1.079 [1.050, 1.108]<br>0.58 / 0.576 |
| Sticky Q-learning | 0.995 [0.798, 1.179]<br>0.62 / 0.530 | 0.882 [0.771, 0.997]<br>0.68 / 0.459 | 0.910 [0.813, 1.009]<br>0.66 / 0.477 | 1.022 [0.988, 1.056]<br>0.60 / 0.536 |
| Claude (Haiku) | 1.468 [1.326, 1.599]<br>0.33 / 0.847 | 1.449 [1.320, 1.569]<br>0.32 / 0.857 | 1.454 [1.352, 1.550]<br>0.32 / 0.854 | — |
| Claude (Haiku, calibrated) | 1.322 [1.265, 1.375]<br>0.33 / 0.728 | 1.287 [1.228, 1.340]<br>0.32 / 0.715 | 1.294 [1.248, 1.336]<br>0.32 / 0.717 | — |

The cognitive-model results for the confirmatory 60 are identical whether they come from the
confirmatory run or from the all-eligible fits. The all-eligible column shows that the
confirmatory sample's baselines are typical, if slightly better than average.

**Pre-specified tests** (Claude minus comparison model; positive NLL and Brier differences mean Claude is worse, and positive accuracy differences mean Claude is better):

| Family | Comparison | Metric | Pilot Δ [95% CI] | Confirmatory Δ [95% CI] | Confirmatory p (Holm) | Pooled Δ [95% CI] |
|---|---|---|---|---|---|---|
| Primary | Sticky Q-learning | NLL | +0.47 [+0.21, +0.75] | +0.57 [+0.38, +0.74] | 1.0e-07 | +0.54 [+0.39, +0.69] |
| Primary | Q-learning | NLL | +0.44 [+0.20, +0.69] | +0.45 [+0.26, +0.62] | 7.5e-07 | +0.45 [+0.29, +0.59] |
| Secondary | Uniform | NLL | +0.08 [-0.06, +0.21] | +0.06 [-0.07, +0.18] | 0.227 | +0.07 [-0.03, +0.16] |
| Secondary | Uniform | NLL (calibrated) | -0.06 [-0.12, -0.01] | -0.10 [-0.16, -0.05] | 0.010 | -0.09 [-0.14, -0.05] |
| Secondary | Uniform | Accuracy | +0.08 [-0.02, +0.19] | +0.07 [+0.002, +0.14] | 0.296 | +0.07 [+0.01, +0.13] |
| Secondary | Uniform | Brier | +0.10 [-0.01, +0.20] | +0.11 [+0.02, +0.19] | 0.018 | +0.10 [+0.04, +0.17] |
| Secondary | WSLS | NLL | +0.18 [+0.03, +0.33] | +0.23 [+0.10, +0.35] | 0.002 | +0.22 [+0.11, +0.32] |
| Secondary | WSLS | NLL (calibrated) | +0.04 [-0.03, +0.10] | +0.07 [+0.01, +0.13] | 0.018 | +0.06 [+0.01, +0.11] |
| Secondary | WSLS | Accuracy | -0.09 [-0.20, +0.03] | -0.18 [-0.25, -0.10] | 3.9e-04 | -0.15 [-0.22, -0.09] |
| Secondary | WSLS | Brier | +0.16 [+0.05, +0.28] | +0.22 [+0.14, +0.31] | 6.3e-05 | +0.21 [+0.14, +0.28] |

**Primary hypotheses.** Both are confirmed: Claude predicts worse than sticky Q-learning and
than Q-learning.

**Secondary hypotheses.**
- *Claude vs uniform.* Raw NLL is not significantly different. Calibrated NLL is significantly
  better than uniform. The Brier score is significantly worse than uniform.
- *Accuracy vs uniform.* The bootstrap CI only just excludes 0, but the pre-specified Wilcoxon
  test is not significant (p = 0.30). I treat this difference as unresolved.
- *Claude vs WSLS.* Claude is worse on all four measures, including after calibration.

Sticky Q-learning was the best model for 32 of the 60 confirmatory participants, followed by
Q-learning (16), Claude (6), WSLS (5) and uniform (1).

![Mean NLL per model and sample](figures/fig1_model_nll.png)

*Figure 1. Out-of-sample NLL per trial by model and sample, with 95% bootstrap CIs over
participants. The dashed line is chance (ln 4). "Calibrated" is Claude after
leave-one-participant-out temperature scaling.*

![Per-participant NLL](figures/fig2_participant_scatter.png)

*Figure 2. Mean NLL per participant, sticky Q-learning vs Claude. Points below the diagonal
favour Claude. Hollow points are pilot participants.*

**Calibration.** The cross-validated temperature is T ≈ 2.4 (2.29–2.49 across confirmatory folds;
mean 2.5 in the pilot), so Claude's probabilities must be substantially flattened to be
calibrated. Claude assigned less than 0.1 to the human's actual choice on 14% of confirmatory
trials, compared with 5% for sticky Q-learning. Calibration removes most of Claude's
disadvantage against uniform, but only about a third of its gap to Q-learning (raw 1.449 →
calibrated 1.287, vs 1.000). The remaining gap is weak prediction, not just overconfidence.

**Behavioural signatures (confirmatory).**

| Rate | Humans | Claude | Sticky Q-learning |
|---|---|---|---|
| Win-stay | 80% | 35% | 54% |
| Lose-shift | 41% | 65% | 53% |
| Overall repeat rate | 70% | | |

Claude's predictions are much more switch-prone than the people they describe, and so, to a
lesser degree, are all the fitted models.

![Win-stay / lose-shift](figures/fig3_wsls_behavior.png)

*Figure 3. Human win-stay and lose-shift rates (confirmatory evaluation trials) compared with the
rates implied by each model's probability of repeating the previous choice. A trial counts as
a win if its reward is at least the previous trial's reward. Error bars are 95% bootstrap CIs
over participants.*

**Recency vs cumulative value (confirmatory).** The two standardised predictors correlate at
r = 0.67.

| Weight | Humans | Claude |
|---|---|---|
| Cumulative mean, β_cum | −0.01 [−0.29, 0.26] | 1.14 [1.04, 1.25] |
| Recency-weighted Q-value, β_rec | 1.40 [1.07, 1.82] | −0.25 [−0.36, −0.15] |
| Share on cumulative, ρ | −0.00 [−0.16, 0.18] | 0.82 [0.77, 0.88] |

The difference ρ_Claude − ρ_human = 0.83 [0.64, 0.99] lies entirely above 0. By the
pre-specified rule, **"Claude weights cumulative history more than humans do" is supported.**
Two caveats apply:
- The Q-values use each participant's own fitted α, which favours the recency predictor for the
  humans.
- Because the predictors are correlated, Claude's negative β_rec should be read as conditional
  on the cumulative mean.

The pooled sample gives the same picture (Δρ = 0.86 [0.70, 1.00]).

![Recency vs cumulative weights](figures/fig4_recency_logit.png)

*Figure 4. Pooled conditional-logit weights (per SD) for the cumulative mean and the
recency-weighted Q-value, fitted to the humans' choices and to Claude's probability vectors
(confirmatory sample). Error bars are participant-clustered bootstrap 95% CIs (2,000
resamples).*

**Error analysis (confirmatory).** Claude's NLL disadvantage relative to sticky Q-learning grows
with how often a participant repeats their previous choice (Spearman ρ = 0.44 [0.16, 0.68],
p = 0.0004, n = 60). This is consistent with its underestimate of win-stay.

Pilot illustration (participants 413, 434 and 492; not a statistical result): each exploited one arm for about 55
trials, switched to a second arm after the first one's payoff declined, and kept choosing the
second arm. Claude put 0.7–0.8 on the abandoned arm, which had the highest long-run average.

![Error analysis](figures/fig5_error_analysis.png)

*Figure 5. Each confirmatory participant's repeat rate in the evaluation window against the
difference between Claude's and sticky Q-learning's NLL. Points above 0 favour sticky
Q-learning.*

The confirmatory run took 1,207 CLI calls for 1,200 predictions, at a mean of 1.9 s per call.
There were 7 malformed-output retries and 1 parse failure. Input totalled about 2.9M tokens and
output about 47k.

## Exploratory model comparison (added after the confirmatory run)

This comparison was planned after the confirmatory results were known. It is exploratory and
does not change the confirmatory conclusions above. The plan below was committed (commit
`1c737e6`) before any Sonnet prediction was made, and is kept here unchanged. The deviation from
it and the results follow after it.

### Plan (as committed)

**Sample and design.** The sample is the first 30 of the 60 confirmatory participants, in
sampled order. It uses the same 20 evaluation trials, prompt, system prompt, CLI flags and
parser as before, so every comparison with Haiku is paired. Responses are cached under a key
that includes both the model and the effort setting.

**Conditions.**
- *Claude Haiku* (`claude-haiku-5-5`): the existing confirmatory predictions, made with default
  CLI settings (no `--effort` flag; the documented default is `medium`). Across all cached Haiku
  calls, Haiku used a mean of 7.2 thinking tokens per call, and 42 of 1,613 calls thought at all.
- *Claude Sonnet, effort low* (`--model sonnet --effort low`).
- *Claude Sonnet, effort max* (`--model sonnet --effort max`).

**This is an effort manipulation, not thinking on vs off.** Extended thinking cannot be disabled
on these models. The Claude Code documentation states that `alwaysThinkingEnabled: false` and
`MAX_THINKING_TOKENS=0` have no effect on Sonnet 5.5 and Haiku 5.5. These models use adaptive
reasoning and decide how much to think, and a thinking-token budget is ignored. A quick check
confirmed this: Sonnet still thought with the toggle set to off. `--effort` is the only
documented control over how much thinking happens. The thinking and output tokens of every call
are logged, and mean thinking tokens per condition are reported, so it can be verified that the
two effort levels actually produced different amounts of thinking.

**Comparisons.** There are two contrasts:
- *Model scale:* Sonnet (effort low) − Haiku.
- *Effort:* Sonnet (effort max) − Sonnet (effort low).

Each contrast is tested on three metrics:
- raw NLL;
- leave-one-participant-out temperature-calibrated NLL, with the temperature fitted separately
  for each condition within the 30 participants;
- accuracy.

Each test uses a paired 95% bootstrap CI over participants (10,000 resamples) and a Wilcoxon
signed-rank test, with Holm correction across these 6 tests. The scale contrast is not a pure
model-size contrast, because Haiku ran at its default effort (`medium`) and Sonnet at `low`.
Sonnet (effort max) vs Haiku and all comparisons with the cognitive models are reported
descriptively only.

**Recency vs cumulative value.** The same conditional logit as in the confirmatory analysis is
fitted to each condition's probability vectors and to the humans' choices on the 30
participants. It reports β_cum, β_rec, ρ and ρ_condition − ρ_human, with participant-clustered
bootstrap CIs.

### Deviation from the plan

The plan specified Sonnet at effort `low` and effort `max`, and both passed the 2-participant
cost check.
- *Effort max:* the manipulation was verified. Sonnet thought on all 40 calls, with a mean of
  4,010 thinking tokens per call (median 2,236) and a mean of 31 s per call.
- *Projected cost:* at max effort, the full run would have needed about 2.3M output tokens and
  2.4 hours.

The full max-effort run was therefore postponed because of subscription usage limits. It was
replaced by Sonnet at effort `high`, which passed its own cost check with a mean of 113 thinking
tokens and 3.3 s per call. The effort contrast is therefore effort `high` − effort `low`. This
condition was chosen after the plan commit, but before any full-run outcome was seen. All other
parts of the plan are unchanged. The cost-check records for all three effort levels are in
`results/exploratory/cost_check_report.json`.

### Results (exploratory, n = 30)

The conditions are described by the thinking they actually produced, not as thinking on or off.
Thinking cannot be disabled on these models.

| Condition | Mean thinking tokens / call | Calls that thought | Mean output tokens | Seconds / call |
|---|---|---|---|---|
| Haiku, default settings (`medium`) | 2.7 | 6 / 605 | 39 | 1.9 |
| Sonnet, effort `low` | 7.0 | 29 / 600 | 43 | 2.4 |
| Sonnet, effort `high` | 77 | 353 / 600 | 113 | 3.0 |
| Sonnet, effort `max` (cost check only, 2 participants) | 4,010 | 40 / 40 | 4,045 | 31 |

| Model (same 30 participants and trials) | Mean NLL [95% CI] | Calibrated NLL | Accuracy | Brier |
|---|---|---|---|---|
| Uniform | 1.386 | | 0.250 | 0.750 |
| WSLS | 1.207 [1.161, 1.253] | | 0.499 | 0.624 |
| Q-learning | 0.921 [0.765, 1.078] | | 0.631 | 0.490 |
| Sticky Q-learning | 0.822 [0.669, 0.985] | | 0.698 | 0.425 |
| Claude Haiku | 1.579 [1.411, 1.731] | 1.336 | 0.235 | 0.958 |
| Claude Sonnet, effort `low` | 0.743 [0.610, 0.885] | 0.732 | 0.748 | 0.376 |
| Claude Sonnet, effort `high` | **0.696** [0.569, 0.830] | **0.676** | **0.781** | **0.347** |

The planned paired comparisons (6 tests, Holm-corrected):

| Contrast | Metric | Δ [95% CI] | p (Holm) | First condition better in |
|---|---|---|---|---|
| Model scale: Sonnet `low` − Haiku | NLL | −0.84 [−1.05, −0.61] | 1.6e-6 | 26 / 30 |
| Model scale: Sonnet `low` − Haiku | Calibrated NLL | −0.60 [−0.75, −0.45] | 1.2e-6 | 27 / 30 |
| Model scale: Sonnet `low` − Haiku | Accuracy | +0.51 [0.39, 0.63] | 2.3e-5 | 24 / 30 |
| Effort: Sonnet `high` − Sonnet `low` | NLL | −0.048 [−0.066, −0.031] | 9.4e-6 | 25 / 30 |
| Effort: Sonnet `high` − Sonnet `low` | Calibrated NLL | −0.056 [−0.078, −0.035] | 9.7e-6 | 25 / 30 |
| Effort: Sonnet `high` − Sonnet `low` | Accuracy | +0.033 [0.014, 0.054] | 0.006 | 12 / 30 |

**Model scale is the large effect.** Sonnet at low effort, which barely thinks, is far better
than Haiku on every metric. The effort contrast is small but consistent.

**Comparison with the cognitive models (descriptive only; not part of the planned tests).**

| Comparison | Mean Δ NLL [95% CI] | Wilcoxon p (uncorrected) | Sonnet better in |
|---|---|---|---|
| Sonnet `low` − sticky Q-learning | −0.08 [−0.24, 0.04] | 0.72 | 14 / 30 |
| Sonnet `high` − sticky Q-learning | −0.13 [−0.28, −0.01] | 0.12 | 19 / 30 |

By lowest NLL, Sonnet `high` is the best model for 15 of the 30 participants. With n = 30 and no
pre-specified test, this is at most a hypothesis for a future confirmatory run: Sonnet is at
least as good as the cognitive models here.

**Calibration.** Haiku needs strong flattening on this subsample (T = 3.2). Sonnet is slightly
*under*confident (T = 0.81 at `low`, 0.77 at `high`), and calibration changes its NLL very little.

**Behaviour.**

| Rate | Humans | Haiku | Sonnet `low` | Sonnet `high` |
|---|---|---|---|---|
| Win-stay | 78% | 30% | 66% | 68% |
| Lose-shift | 41% | 70% | 43% | 43% |

Sonnet reproduces the human pattern of sticky, mostly win-staying behaviour far better than Haiku
or any fitted model.

**Recency vs cumulative value.** On this subsample, humans have ρ = −0.13 [−0.29, 0.13].

| Condition | Share on cumulative ρ [95% CI] | ρ − ρ_human [95% CI] |
|---|---|---|
| Haiku | 0.80 [0.72, 0.87] | 0.92 [0.67, 1.08] |
| Sonnet `low` | 0.06 [−0.11, 0.20] | 0.18 [0.06, 0.25] |
| Sonnet `high` | −0.01 [−0.16, 0.16] | 0.12 [0.02, 0.17] |

Haiku's predictions load on the cumulative mean. Sonnet's, like the humans' choices, load almost
entirely on recency-weighted value, with a small residual difference.

![Model comparison](figures/fig6_model_comparison.png)

*Figure 6. Exploratory comparison on the first 30 confirmatory participants (same trials for every
model). Bars show raw mean NLL with 95% bootstrap CIs over participants. Diamonds show the
leave-one-participant-out temperature-calibrated NLL for each Claude condition. The dashed line
is chance (ln 4).*

These results come with caveats:
- They are exploratory, from 30 participants, and include the deviation above.
- The scale contrast also differs in effort setting: Haiku used its default `medium`, and Sonnet
  used `low`.
- Contamination is a more serious concern for a larger model. Sonnet may have seen Psych-101 or
  papers analysing this task in pretraining, and this study cannot rule that out.

## Evaluation concepts used in this project

| Concept | Meaning | Where it is applied |
|---|---|---|
| Held-out evaluation | Score predictions only on data not used for fitting | First half fits, second-half trials 1–20 evaluate |
| Trivial and strong baselines | Bracket the LLM between chance and established models | Uniform and WSLS; Q-learning and sticky Q-learning |
| Proper scoring rules vs accuracy | NLL and Brier reward honest probabilities; accuracy ignores confidence | NLL is primary; accuracy and Brier are secondary |
| Calibration | Whether stated probabilities match observed frequencies | Leave-one-participant-out temperature scaling |
| Participant-level paired inference | Participants, not trials, are the independent units | Paired differences, bootstrap over participants, Wilcoxon |
| Multiple comparisons (Holm) | Control false positives across a family of tests | 2 primary tests; 8 secondary tests |
| Sample size and precision | Choose N for a target CI width, not a pilot effect | N = 60 gives about ±0.08 NLL vs uniform |
| Behavioural signatures | Check whether predictions reproduce qualitative behaviour | Win-stay / lose-shift rates; recency vs cumulative logit |
| Error analysis | Find where a model fails, not only how much | Repeat rate vs NLL gap; pilot illustrations |
| Prompt frozen before results | Avoid tuning on the evaluation data | Prompt fixed before the pilot; plan committed before the confirmatory run |
| Contamination | The test data may be in the model's training data | Psych-101 is public (see Limitations) |
| Reproducibility | One command, fixed seeds, cached responses | `run_all.py`, seeds 42 and 43, `.cache/claude/` |

## Where mechanistic interpretability would come in

This study is behavioural only, because Claude's internal activations are not accessible.
Four tools would be needed to look inside a model:
- The *residual stream* is the running vector representation that each transformer layer reads
  from and adds to.
- A *linear probe* is a simple classifier or regression trained on residual-stream activations
  to test whether a quantity is linearly decodable from them.
- A *steering vector* is a direction added to the residual stream to push the model's behaviour
  along it.
- *Activation patching* replaces activations from one input with those from another to test
  whether a component causally carries some information.

The natural extension uses an open-weight model, scored by the likelihood of the choice token,
in three steps:
1. Train a linear probe on residual-stream activations at each choice position, decoding each
   option's recency-weighted value and its cumulative mean.
2. Check which quantity is represented, and at which layers.
3. Steer or patch along that direction, and test whether the predicted choice probabilities
   shift as the behavioural analysis above would predict.

## Open problems

- **Extended reasoning.** Guiomar, Torre et al. (2026) find that extended reasoning is the main
  driver of LLM performance in a probabilistic reasoning task. Here, raising Sonnet's effort from
  `low` to `high` gave a small gain. The pre-registered `max`-effort run (about 4,000 thinking
  tokens per call) is still open.
- **Model scale.** The large Haiku-to-Sonnet gain was found in exploratory data. It should be
  confirmed on fresh participants, together with Opus, at a matched effort level.
- **Token-likelihood scoring.** Score an open-weight model by choice-token likelihood instead
  of stated probabilities.
- **The probe experiment** described above.
- **A stronger baseline.** Try a Kalman-filter learner with an exploration bonus.
- **LLM as predictor vs LLM as agent.** This study asks the LLM to predict a human. A separate
  question is how the LLM behaves when it plays the task itself.

## Limitations

- **Not a test of Centaur's approach.** This study differs from Binz et al. (2025) in the two
  respects most likely to matter.
  - Centaur is Llama 3.1 70B fine-tuned on Psych-101, including this task. Here, a
    general-purpose LLM is used zero-shot and in context.
  - Centaur is scored by choice-token likelihood. Here, Claude states probabilities in JSON,
    because the CLI exposes no token log-probabilities. Stated probabilities are coarse and
    untrained for calibration, as the fitted temperature of about 2.4 shows.
  - The study therefore shows that one convenient zero-shot usage pattern does not work well
    for this task. It does not show that LLM-based models of cognition cannot work.
- **Scope and sample size.** The study covers one task, so its conclusions may not transfer to
  other paradigms. The shared payoff schedule means the evaluation window covers the same phase
  of the task for everyone. The confirmatory sample has 60 participants with 20 evaluation
  trials each. Non-significant differences should not be read as equivalence.
- **Model and prompt.** The confirmatory study tested only the smallest model, with one prompt,
  default CLI settings and no few-shot examples. Sonnet was tested only in exploratory data.
  Thinking cannot be disabled on these models, so effort is a graded manipulation verified by
  measured thinking tokens. The prompt was not tuned on the outcomes.
- **Baselines.**
  - With continuous payoffs, defining a win as a reward ≥ the previous reward is a noisy proxy,
    and it makes WSLS a weak baseline. The mean ε is 0.69 in the confirmatory sample, where 2
    of 60 reach ε = 1 (WSLS becomes uniform), and 0.71 across all eligible participants (58
    of 779 at ε = 1).
  - A Kalman-filter learner with an exploration bonus would probably beat the Q-learning
    models.
  - The cognitive models are fitted per participant, whereas the LLM sees the same trials only
    in context.
  - The calibration, recency and error analyses were motivated by the pilot. They were
    specified before the confirmatory data were collected.
- **Contamination.** Psych-101 is public, so parts may appear in the LLMs' pretraining data. It
  evidently did not help Haiku. For Sonnet's much better predictions, contamination cannot be
  ruled out.
- **Serial dependence.** Evaluation trials are consecutive and serially dependent, which is why
  inference is done at the participant level.

## Reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                         # offline tests
python run_all.py --cost-check # optional: Claude on 2 confirmatory participants, call statistics
python run_all.py --cost-check-effort high  # optional: Sonnet at one effort level, 2 participants
python run_all.py              # pilot, baselines, confirmatory run, exploratory comparison, figures
```

`run_all.py` streams Psych-101 once and keeps only the `bahrami2020four` rows in `data/`. It
needs a logged-in Claude Code CLI and removes `ANTHROPIC_API_KEY` from the subprocess, so the
CLI uses the subscription. Responses cached in `.cache/claude/` are reused, so a rerun makes no
new calls. The cache is not distributed, so a fresh clone makes about 1,600 Haiku calls and
1,200 Sonnet calls, and its Claude numbers will differ slightly because sampling is stochastic.

The pipeline writes per-trial predictions, summary tables and statistical tests to `results/`.
The pilot files are at the top level, the confirmatory files are in `results/confirmatory/`,
and the exploratory files are in `results/exploratory/`. It also regenerates the six figures in
`figures/`.

## References

- Bahrami, B., & Navajas, J. (2020). Four-armed restless bandit data, `bahrami2020four` in
  Psych-101 (as cited in Binz et al., 2025).
- Binz, M., et al. (2025). A foundation model to predict and capture human cognition. *Nature*.
- Daw, N. D., O'Doherty, J. P., Dayan, P., Seymour, B., & Dolan, R. J. (2006). Cortical
  substrates for exploratory decisions in humans. *Nature*, 441, 876–879.
- Guiomar, G., Torre, E., Shavina, V., Moure, P., Giulianelli, M., Liu, S.-C., & Mante, V.
  (2026). Reasoning under uncertainty in humans and language models. arXiv:2602.08693.

## License

The code is released under the MIT license (see `LICENSE`). The three transcripts in
`tests/fixtures/` are from Psych-101 (Apache-2.0).

## Author

Mehdi Shakibayi, MSc Data Science for Economics and Health, Università degli Studi di Milano
