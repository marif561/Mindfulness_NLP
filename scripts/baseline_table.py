"""Baseline demographics by group with chi-square or two-sided Fisher tests (Table 2).

    python scripts/baseline_table.py --data examples/demographics.csv
"""

import argparse

import pandas as pd

from mbinlp.stats import baseline_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--group", default="group")
    ap.add_argument("--variables", nargs="+", default=["gender", "age_band", "marital", "education"])
    args = ap.parse_args()
    df = pd.read_csv(args.data)
    groups = list(dict.fromkeys(df[args.group]))
    for var in args.variables:
        tab = pd.crosstab(df[var], df[args.group])[groups]
        res = baseline_test(tab.to_numpy())
        print(f"\n{var}  ({res['test']}, p = {res['p']:.3f})")
        pct = tab / tab.sum() * 100
        for cat in tab.index:
            print("  " + f"{cat:<16}" + "".join(f"{tab.loc[cat, g]:>4} ({pct.loc[cat, g]:4.1f}%)" for g in groups))


if __name__ == "__main__":
    main()
