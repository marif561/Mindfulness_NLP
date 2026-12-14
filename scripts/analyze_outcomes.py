"""Score the questionnaires and run the completer mixed ANOVAs (Tables 3A and 3B).

    python scripts/analyze_outcomes.py --data examples/questionnaires.csv --out results/

Input: one row per participant and time point, columns participant_id, group (MBI or PRP),
time (pre or post) and item columns. Writes scored.csv, alphas.csv and anova.csv.
"""

import argparse
import warnings
from pathlib import Path

import pandas as pd

from mbinlp.scoring import PREFIX, load_keys, score_all, subscale_alphas
from mbinlp.stats import anova_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.data)
    keys = load_keys()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scored = score_all(raw, keys)
    for w in {str(c.message) for c in caught}:
        print("warning:", w)
    scored.to_csv(out / "scored.csv", index=False)

    alpha_rows = []
    for scale in keys:
        if not any(c.startswith(PREFIX[scale] + "_") for c in raw):
            continue
        for time in ("pre", "post"):
            for sub, a in subscale_alphas(raw[raw.time == time], scale, keys).items():
                alpha_rows.append({"scale": scale, "subscale": sub, "time": time, "alpha": a})
    pd.DataFrame(alpha_rows).to_csv(out / "alphas.csv", index=False)

    outcomes = [c for c in scored if c not in ("participant_id", "group", "time")]
    wide = scored.pivot_table(index=["participant_id", "group"], columns="time", values=outcomes)
    wide.columns = [f"{o}_{t}" for o, t in wide.columns]
    wide = wide.reset_index().dropna()                       # completers only, as in the paper
    print(f"completers: {wide.group.value_counts().to_dict()}")
    table = anova_table(wide, outcomes)
    table.to_csv(out / "anova.csv", index=False)
    show = table[["outcome", "F_time", "p_time", "F_interaction", "eta_interaction", "p_interaction", "q_interaction"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
