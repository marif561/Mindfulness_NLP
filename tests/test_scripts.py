import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_full_pipeline_on_synthetic_data(tmp_path):
    data = tmp_path / "data"
    run(ROOT / "scripts" / "make_synthetic.py", "--out", data)
    out = tmp_path / "results"
    txt = run(ROOT / "scripts" / "analyze_outcomes.py", "--data", data / "questionnaires.csv", "--out", out)
    assert "completers: {'MBI': 23, 'PRP': 20}" in txt
    table = pd.read_csv(out / "anova.csv")
    assert len(table) == 19 and table["q_interaction"].between(0, 1).all()      # the paper's 19 interactions
    assert set(pd.read_csv(out / "alphas.csv")["time"]) == {"pre", "post"}

    txt = run(ROOT / "scripts" / "baseline_table.py", "--data", data / "demographics.csv")
    assert "gender" in txt and "p = " in txt

    run(ROOT / "scripts" / "analyze_text.py", "--data", data / "responses.csv", "--out", out, "--skip-models")
    summary = json.loads((out / "text_summary.json").read_text())
    assert summary["challenges"]["n"] == 43
    assert set(summary["challenges"]["themes"]) == {"academic", "emotional", "lifestyle", "future"}


def test_check_paper_script():
    out = run(ROOT / "scripts" / "check_paper.py")
    assert "accuracy 0.84 (36/43)" in out and "retention 64.2%" in out
