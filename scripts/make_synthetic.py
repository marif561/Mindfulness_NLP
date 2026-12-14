"""Write a SYNTHETIC dataset shaped like the trial's, so every script can run without real data.

    python scripts/make_synthetic.py --out examples/

Nothing here comes from participants. Item answers are random draws with a built-in
improvement from pre to post, and the open-ended answers are assembled from invented
phrases. Group sizes follow the paper: 36 MBI and 31 PRP randomized, 23 and 20 completers.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ITEMS = {"dass": (21, 0, 3), "scs": (26, 1, 5), "ffmq": (24, 1, 5), "whoqol": (26, 1, 5)}
OPENINGS = ["Most weeks", "During the program", "Lately", "This semester", "At the start"]
STRESSORS = ["exam deadlines kept piling up", "my thesis workload felt heavy", "I worried about my visa and money",
             "I felt lonely being far from my family", "my sleep routine was disrupted", "career uncertainty was on my mind",
             "I was tired after long classes", "family expectations weighed on me"]
ENDINGS = ["and the breathing exercises helped a little.", "but I tried to practice every day.",
           "so I joined the sessions when I could.", "and I am still adjusting.", "and it was hard to keep a routine."]


def items(rng, prefix, n, lo, hi, centre, size):
    vals = np.clip(np.rint(rng.normal(centre, 0.9, (size, n))), lo, hi).astype(int)
    return pd.DataFrame(vals, columns=[f"{prefix}_{i}" for i in range(1, n + 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = ["MBI"] * 36 + ["PRP"] * 31
    ids = [f"S{i:03d}" for i in range(1, 68)]
    completers = set(rng.choice(ids[:36], 23, replace=False)) | set(rng.choice(ids[36:], 20, replace=False))

    frames = []
    for time, shift in (("pre", 0.0), ("post", 0.5)):
        keep = [i for i in ids if time == "pre" or i in completers]
        g = [groups[ids.index(i)] for i in keep]
        parts = [pd.DataFrame({"participant_id": keep, "group": g, "time": time})]
        for prefix, (n, lo, hi) in ITEMS.items():
            centre = (lo + hi) / 2 + (-shift if prefix == "dass" else shift) - (0.8 if prefix == "dass" else 0)
            parts.append(items(rng, prefix, n, lo, hi, centre, len(keep)))
        frames.append(pd.concat(parts, axis=1))
    q = pd.concat(frames, ignore_index=True)
    q.to_csv(out / "questionnaires.csv", index=False)

    demo = pd.DataFrame({
        "participant_id": ids, "group": groups,
        "gender": rng.choice(["male", "female"], 67, p=[0.67, 0.33]),
        "age_band": rng.choice(["18-25", "26-30", "31-35"], 67),
        "marital": rng.choice(["single", "married"], 67, p=[0.86, 0.14]),
        "education": rng.choice(["undergraduate", "masters", "phd", "other"], 67, p=[0.28, 0.28, 0.42, 0.02]),
    })
    demo[demo.participant_id.isin(completers)].to_csv(out / "demographics.csv", index=False)

    rows = []
    for i in sorted(completers):
        text = f"{rng.choice(OPENINGS)} {rng.choice(STRESSORS)}, {rng.choice(ENDINGS)}"
        label = "negative" if any(w in text for w in ("lonely", "worried", "weighed", "hard")) else "neutral"
        rows.append({"participant_id": i, "group": groups[ids.index(i)], "question": "challenges",
                     "text": text, "reference_label": label})
    pd.DataFrame(rows).to_csv(out / "responses.csv", index=False)
    print(f"synthetic data written to {out}/ ({len(q)} questionnaire rows, {len(rows)} responses)")


if __name__ == "__main__":
    main()
