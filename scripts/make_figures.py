"""README figures from the preprint's Table 3 (paper_data/table3_anova.csv).

    python scripts/make_figures.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"
MBI, PRP = "#257de0", "#f47230"            # categorical slots 1 and 2 (validated)
SIG, NS = "#257de0", "#b6d5f8"


def load():
    return {r["outcome"]: r for r in csv.DictReader((ROOT / "paper_data" / "table3_anova.csv").open())}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)


def distress(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, name in zip(axes, ("Depression", "Anxiety", "Stress")):
        r = rows[f"DASS {name}"]
        style(ax)
        ax.grid(axis="y", color=GRID)
        ends = {}
        for g, color, label in (("mbi", MBI, "MBI"), ("prp", PRP, "PRP")):
            y = [float(r[f"{g}_pre_mean"]), float(r[f"{g}_post_mean"])]
            ax.plot([0, 1], y, color=color, lw=2, marker="o", ms=8, mec="white", mew=2)
            ends[label] = y[1]
        # direct labels at the line ends, pushed apart when they would overlap
        lo, hi = sorted(ends, key=ends.get)
        gap = 0.07 - (ends[hi] - ends[lo])
        if gap > 0:
            ends[lo] -= gap / 2
            ends[hi] += gap / 2
        for label, y_end in ends.items():
            ax.text(1.08, y_end, label, va="center", fontsize=9, color=INK)
        ax.set_xticks([0, 1], ["Pre", "Post"])
        ax.set_xlim(-0.15, 1.3)
        q = r["q_interaction"]
        ax.set_title(f"{name}\ntime x group p = {r['p_interaction']}, q = {q}", loc="left", color=INK, fontsize=10)
    axes[0].set_ylabel("DASS-21 mean item score (0-3)", color=MUTED, fontsize=9)
    axes[0].set_ylim(0, 1.4)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def interactions(rows, out):
    items = sorted(rows.values(), key=lambda r: float(r["eta_interaction"]))
    fig, ax = plt.subplots(figsize=(8, 6.2))
    style(ax)
    ax.grid(axis="x", color=GRID)
    for y, r in enumerate(items):
        eta, q = float(r["eta_interaction"]), float(r["q_interaction"])
        ax.barh(y, eta, height=0.6, color=SIG if q < 0.05 else NS)
        ax.text(eta + 0.004, y, f"{eta:.2f}", va="center", fontsize=8, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_yticks(range(len(items)), [r["outcome"] for r in items], fontsize=8.5, color=INK)
    ax.set_xlabel("Partial eta squared, time x group interaction", color=MUTED, fontsize=9)
    ax.set_xlim(0, 0.36)
    for x, lab in ((0.01, "small"), (0.06, "medium"), (0.14, "large")):
        ax.axvline(x, color=MUTED, lw=0.7, ls=":", zorder=0)
        ax.text(x, len(items) - 0.2, lab, fontsize=7.5, color=MUTED, ha="center")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SIG, label="FDR q < .05"), Patch(color=NS, label="not significant after FDR")],
              frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    ax.set_title("Which outcomes changed differently by group (19 tests)", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    rows = load()
    (ROOT / "assets").mkdir(exist_ok=True)
    distress(rows, ROOT / "assets" / "distress_pre_post.png")
    interactions(rows, ROOT / "assets" / "interaction_effects.png")
    print("figures written to assets/")
