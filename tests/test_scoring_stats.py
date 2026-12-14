import numpy as np
import pandas as pd
import pytest

from mbinlp.scoring import cronbach_alpha, load_keys, score_scale
from mbinlp.stats import (baseline_test, benjamini_hochberg, cohen_kappa, fisher_exact_rx2, mixed_anova_2x2,
                          partial_eta_squared)


def frame(prefix, n, values):
    return pd.DataFrame([{f"{prefix}_{i}": v for i, v in zip(range(1, n + 1), row)} for row in values])


# --- scoring ------------------------------------------------------------------------------
def test_dass_mean_item_scores():
    keys = load_keys()
    row = [0] * 21
    for i in keys["dass21"]["subscales"]["depression"]:
        row[i - 1] = 3
    s = score_scale(frame("dass", 21, [row]), "dass21")
    assert s.loc[0, "dass21_depression"] == 3 and s.loc[0, "dass21_anxiety"] == 0
    assert sorted(i for v in keys["dass21"]["subscales"].values() for i in v) == list(range(1, 22))


def test_scs_negative_subscales_are_reversed():
    s = score_scale(frame("scs", 26, [[1] * 26]), "scs")
    assert s.loc[0, "scs_self_kindness"] == 1            # positive subscale: as answered
    assert s.loc[0, "scs_self_judgment"] == 5            # negative subscale: 6 - 1
    assert sorted(i for v in load_keys()["scs"]["subscales"].values() for i in v) == list(range(1, 27))


def test_whoqol_transform_and_reverse_items():
    s = score_scale(frame("whoqol", 26, [[5] * 26, [1] * 26]), "whoqol_bref")
    assert s.loc[0, "whoqol_bref_social"] == 100 and s.loc[1, "whoqol_bref_social"] == 0
    # physical has reversed items 3 and 4: answering 5 everywhere is not a perfect score
    assert s.loc[0, "whoqol_bref_physical"] == pytest.approx((4 * (5 * 5 + 1 + 1) / 7 - 4) * 100 / 16)


def test_out_of_range_rejected_and_ffmq_warns():
    with pytest.raises(ValueError):
        score_scale(frame("dass", 21, [[4] * 21]), "dass21")
    with pytest.warns(UserWarning, match="not verified"):
        score_scale(frame("ffmq", 24, [[3] * 24]), "ffmq_sf")


def test_cronbach_alpha():
    x = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 5], "c": [1, 2, 3, 4, 5]})
    assert cronbach_alpha(x) == pytest.approx(1.0)
    y = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 1, 4, 3]})
    # item variances 5/3 each, total-score variance 16/3: alpha = 2 * (1 - (10/3) / (16/3)) = 0.75
    assert cronbach_alpha(y) == pytest.approx(0.75)


# --- mixed ANOVA ----------------------------------------------------------------------------
@pytest.fixture
def trial():
    rng = np.random.default_rng(1)
    g = np.array(["MBI"] * 23 + ["PRP"] * 20)
    pre = rng.normal(1, 0.4, 43)
    post = pre * 0.6 + rng.normal(0, 0.3, 43) - 0.3 * (g == "PRP")
    return pre, post, g


def test_interaction_equals_pooled_t_on_change_scores(trial):
    pre, post, g = trial
    r = mixed_anova_2x2(pre, post, g)
    from scipy import stats
    d = post - pre
    t = stats.ttest_ind(d[g == "MBI"], d[g == "PRP"], equal_var=True).statistic
    assert r.f_interaction == pytest.approx(t ** 2)
    assert r.df == (1, 41) and r.eta_interaction == pytest.approx(partial_eta_squared(r.f_interaction, 1, 41))


def test_matches_statsmodels_type3(trial):
    smf = pytest.importorskip("statsmodels.formula.api")
    from statsmodels.stats.anova import anova_lm
    pre, post, g = trial
    r = mixed_anova_2x2(pre, post, g)
    a = anova_lm(smf.ols("d ~ C(g, Sum)", pd.DataFrame({"d": post - pre, "g": g})).fit(), typ=3)
    assert r.f_interaction == pytest.approx(a.loc["C(g, Sum)", "F"])
    assert r.f_time == pytest.approx(a.loc["Intercept", "F"])        # unweighted (type III) time effect


def test_incomplete_pairs_dropped(trial):
    pre, post, g = trial
    post = post.copy()
    post[:3] = np.nan
    assert sum(mixed_anova_2x2(pre, post, g).n.values()) == 40


# --- FDR, baseline tests, kappa ---------------------------------------------------------------
def test_bh():
    assert benjamini_hochberg([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.0533333, 0.0533333, 0.2])


def test_fisher_rx2_matches_scipy_on_2x2():
    from scipy.stats import fisher_exact
    for t in ([[18, 19], [5, 1]], [[14, 15], [9, 5]], [[3, 0], [0, 3]]):
        assert fisher_exact_rx2(t) == pytest.approx(fisher_exact(t)[1])


def test_baseline_rule():
    assert baseline_test([[14, 15], [9, 5]])["test"] == "chi2"           # all expected >= 5
    assert baseline_test([[18, 19], [5, 1]])["test"] == "fisher"         # an expected count < 5


def test_kappa():
    a = ["neu"] * 8 + ["neg"] * 2
    b = ["neu"] * 7 + ["neg"] * 3
    k = cohen_kappa(a, b)
    assert k["agreement"] == 0.9 and k["kappa"] == pytest.approx((0.9 - 0.62) / 0.38)
    assert k["lo"] < k["kappa"] < k["hi"]
