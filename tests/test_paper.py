"""Checks against the numbers printed in the preprint. See paper_data/ERRATA.md."""

import csv
import json
from pathlib import Path

import pytest
from scipy import stats

from mbinlp.nlp.evaluation import report_from_confusion
from mbinlp.stats import baseline_test, benjamini_hochberg, partial_eta_squared

DATA = Path(__file__).resolve().parents[1] / "paper_data"


def rows(name):
    return list(csv.DictReader((DATA / name).open()))


def test_table3_fdr_q_values_from_F():
    t = rows("table3_anova.csv")
    assert len(t) == 19                                     # "19 time x group interactions were tested"
    q = benjamini_hochberg([stats.f.sf(float(r["F_interaction"]), 1, 41) for r in t])
    for r, qq in zip(t, q):
        assert round(qq, 3) == pytest.approx(float(r["q_interaction"]), abs=1e-9), r["outcome"]


def test_table3_effect_sizes_and_p_within_rounding_of_F():
    for r in rows("table3_anova.csv"):
        f = float(r["F_interaction"])
        # F is printed to two decimals, so eta and p can differ in the last digit
        assert partial_eta_squared(f, 1, 41) == pytest.approx(float(r["eta_interaction"]), abs=0.006)
        assert partial_eta_squared(float(r["F_time"]), 1, 41) == pytest.approx(float(r["eta_time"]), abs=0.006)
        if not r["p_interaction"].startswith("<"):
            assert stats.f.sf(f, 1, 41) == pytest.approx(float(r["p_interaction"]), abs=0.008)


def test_significant_interactions_after_fdr():
    t = rows("table3_anova.csv")
    sig = {r["outcome"] for r in t if float(r["q_interaction"]) < 0.05}
    assert sig == {"DASS Depression", "SCS Self-kindness", "SCS Self-judgment", "SCS Over-identification",
                   "FFMQ Observing", "FFMQ Acting with awareness", "FFMQ Non-judging"}


def test_table5_classifier_metrics():
    cm = {r["reference"]: {k: int(v) for k, v in r.items() if k != "reference"} for r in rows("table5_confusion.csv")}
    rep = report_from_confusion(cm)
    assert rep["correct"] == 36 and round(rep["accuracy"], 2) == 0.84
    assert round(rep["macro_f1"], 2) == 0.76
    assert round(rep["per_class"]["neutral"]["precision"], 2) == 0.91
    assert round(rep["per_class"]["neutral"]["f1"], 2) == 0.90
    assert round(rep["per_class"]["negative"]["f1"], 2) == 0.63
    assert rep["per_class"]["positive"]["precision"] is None


def test_table2_what_the_printed_p_values_are():
    t = rows("table2_baseline.csv")
    tab = {v: [[int(r["mbi"]), int(r["prp"])] for r in t if r["variable"] == v] for v in ("gender", "age", "marital", "education")}
    # Education: printed 0.770 is Pearson chi-square
    assert round(stats.chi2_contingency(tab["education"], correction=False)[1], 3) == 0.770
    # Gender and marital status: printed values are ONE-sided Fisher tests
    assert round(stats.fisher_exact(tab["gender"], alternative="less")[1], 3) == 0.256
    assert round(stats.fisher_exact(tab["marital"], alternative="less")[1], 3) == 0.127
    # Two-sided values a baseline comparison should use
    assert round(baseline_test(tab["gender"])["p"], 3) == 0.324
    assert round(baseline_test(tab["marital"])["p"], 3) == 0.192
    # Age: printed 0.050, counts give 0.043 with both chi-square and the exact test
    assert round(baseline_test(tab["age"], "fisher")["p"], 3) == 0.043
    assert round(baseline_test(tab["age"], "chi2")["p"], 3) == 0.043


def test_participant_flow_and_demographics():
    c = json.loads((DATA / "consort.json").read_text())
    assert c["assessed"] - c["excluded_ineligible"] - c["no_t1_survey"] == sum(c["randomized"].values()) == 67
    for g in ("mbi", "prp"):
        assert c["randomized"][g] - c["no_post_data"][g] == c["completers"][g]
    assert round(100 * 43 / 67, 1) == c["retention_percent"]
    t = rows("table2_baseline.csv")
    assert sum(int(r["mbi"]) for r in t if r["variable"] == "gender") == 23
    assert sum(int(r["prp"]) for r in t if r["variable"] == "gender") == 20
    assert sum(int(r["mbi"]) + int(r["prp"]) for r in t if r["category"] == "female") == c["female"]
    assert sum(int(r["mbi"]) + int(r["prp"]) for r in t if r["category"] == "single") == c["single"]
    assert round(100 * 19 / 23, 1) == 82.6 and round(100 * 17 / 20, 1) == 85.0
