"""Recompute what the paper's printed numbers allow, and flag what doesn't match.

    python scripts/check_paper.py
"""

import csv
import json
from pathlib import Path

from scipy import stats

from mbinlp.nlp.evaluation import report_from_confusion
from mbinlp.stats import baseline_test, benjamini_hochberg, partial_eta_squared

DATA = Path(__file__).resolve().parents[1] / "paper_data"


def table3():
    rows = list(csv.DictReader((DATA / "table3_anova.csv").open()))
    ps = [stats.f.sf(float(r["F_interaction"]), 1, 41) for r in rows]
    qs = benjamini_hochberg(ps)
    print("Table 3: interaction p and BH q recomputed from F (df 1, 41)")
    print(f"{'outcome':<28}{'eta':>6}{'calc':>7}{'p':>8}{'calc':>8}{'q':>7}{'calc':>7}")
    for r, p, q in zip(rows, ps, qs):
        eta = partial_eta_squared(float(r["F_interaction"]), 1, 41)
        print(f"{r['outcome']:<28}{r['eta_interaction']:>6}{eta:>7.3f}{r['p_interaction']:>8}{p:>8.4f}"
              f"{r['q_interaction']:>7}{q:>7.3f}")


def table2():
    rows = list(csv.DictReader((DATA / "table2_baseline.csv").open()))
    print("\nTable 2: baseline tests recomputed from the counts")
    for var in dict.fromkeys(r["variable"] for r in rows):
        sub = [r for r in rows if r["variable"] == var]
        table = [[int(r["mbi"]), int(r["prp"])] for r in sub]
        two = baseline_test(table)
        line = f"  {var:<10} printed {sub[0]['p_printed']}  ->  {two['test']} two-sided {two['p']:.3f}"
        if len(table) == 2:
            one = stats.fisher_exact(table, alternative="less")[1]
            line += f"  (one-sided Fisher {one:.3f})"
        print(line)


def table5():
    cm = {}
    for r in csv.DictReader((DATA / "table5_confusion.csv").open()):
        cm[r["reference"]] = {k: int(v) for k, v in r.items() if k != "reference"}
    rep = report_from_confusion(cm)
    print("\nTable 5: sentiment classifier against human labels")
    for c in ("neutral", "negative"):
        m = rep["per_class"][c]
        print(f"  {c:<9} P {m['precision']:.2f}  R {m['recall']:.2f}  F1 {m['f1']:.2f}")
    print(f"  accuracy {rep['accuracy']:.2f} ({rep['correct']}/{rep['n']})  macro-F1 {rep['macro_f1']:.2f}")
    pred = {c: sum(cm[r][c] for r in cm) for c in ("neutral", "negative")}
    print(f"  classifier labels: neutral {pred['neutral']} ({pred['neutral'] / 43:.1%}), "
          f"negative {pred['negative']} ({pred['negative'] / 43:.1%})")


def flow():
    c = json.loads((DATA / "consort.json").read_text())
    rand = sum(c["randomized"].values())
    print("\nParticipant flow")
    print(f"  {c['assessed']} assessed - {c['excluded_ineligible']} ineligible - {c['no_t1_survey']} no T1 = "
          f"{c['assessed'] - c['excluded_ineligible'] - c['no_t1_survey']} (randomized: {rand})")
    print(f"  completers {sum(c['completers'].values())}, missing post {sum(c['no_post_data'].values())}, "
          f"retention {100 * sum(c['completers'].values()) / rand:.1f}%")


if __name__ == "__main__":
    table3()
    table2()
    table5()
    flow()
