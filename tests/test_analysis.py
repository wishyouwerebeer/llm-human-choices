import numpy as np

from src.analysis import holm, trial_metrics


def test_uniform_accuracy_is_chance_regardless_of_choice():
    for c in range(4):
        assert np.isclose(trial_metrics(np.full(4, 0.25), c)["accuracy"], 0.25)


def test_accuracy_ties_and_clear_argmax():
    p = np.array([0.4, 0.4, 0.1, 0.1])
    assert trial_metrics(p, 0)["accuracy"] == 0.5
    assert trial_metrics(p, 2)["accuracy"] == 0.0
    assert trial_metrics(np.array([0.1, 0.7, 0.1, 0.1]), 1)["accuracy"] == 1.0


def test_nll_and_brier():
    m = trial_metrics(np.full(4, 0.25), 2)
    assert np.isclose(m["nll"], np.log(4))
    assert np.isclose(m["brier"], 0.75)
    assert np.isclose(trial_metrics(np.array([1.0, 0, 0, 0]), 1)["nll"], -np.log(1e-6))


def test_holm():
    assert np.allclose(holm([0.0012, 0.0049, 0.040, 0.261]), [0.0048, 0.0147, 0.080, 0.261])
    assert np.allclose(holm([0.04, 0.01]), [0.04, 0.02])


def test_exploratory_tests_structure_and_holm():
    import pandas as pd
    from src.analysis import (LLM, SONNET_HIGH, SONNET_LOW, SONNET_MAX, calibrated_label, exploratory_tests)
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(12):
        for m, shift in [(LLM, 0.0), (SONNET_LOW, -0.2), (SONNET_HIGH, -0.2)]:
            for lab in (m, calibrated_label(m)):
                rows.append({"participant": str(pid), "model": lab,
                             "nll": 1.4 + shift + rng.normal(0, 0.05),
                             "accuracy": 0.3 - shift, "brier": 0.8})
    out = exploratory_tests(pd.DataFrame(rows))
    assert len(out) == 6 and set(out.contrast) == {"Model scale", "Effort"}
    scale_nll = out[(out.contrast == "Model scale") & (out.metric == "nll")].iloc[0]
    assert scale_nll.mean_diff < -0.1 and scale_nll.n_a_better == 12
    assert np.all(out.p_holm >= out.wilcoxon_p)
    assert calibrated_label(SONNET_MAX) == "Claude (Sonnet, effort max, calibrated)"
