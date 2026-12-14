"""Statistics from Sections 3.7 and 4: mixed ANOVA, FDR, baseline tests, agreement.

The mixed ANOVA here has two time points (pre, post) and two groups, as in the paper.
With two time points it reduces exactly to tests on each participant's change score
d = post - pre, which is what SPSS's GLM repeated measures computes with type III sums of
squares:

* time x group interaction: one-way ANOVA of d across groups, df (1, N - 2)
* main effect of time: the unweighted mean of the group mean changes against zero,
  using the pooled within-group variance of d, df (1, N - 2)
* partial eta squared: F * df1 / (F * df1 + df2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class MixedAnovaResult:
    outcome: str
    n: dict
    means: dict          # {group: (pre mean, pre sd, post mean, post sd)}
    f_time: float
    p_time: float
    eta_time: float
    f_interaction: float
    p_interaction: float
    eta_interaction: float
    df: tuple[int, int]

    def row(self) -> dict:
        out = {"outcome": self.outcome}
        for g, (m1, s1, m2, s2) in self.means.items():
            out.update({f"{g}_pre_mean": m1, f"{g}_pre_sd": s1, f"{g}_post_mean": m2, f"{g}_post_sd": s2})
        out.update(F_time=self.f_time, eta_time=self.eta_time, p_time=self.p_time,
                   F_interaction=self.f_interaction, eta_interaction=self.eta_interaction,
                   p_interaction=self.p_interaction)
        return out


def partial_eta_squared(f: float, df1: int, df2: int) -> float:
    return f * df1 / (f * df1 + df2)


def mixed_anova_2x2(pre: np.ndarray, post: np.ndarray, group: np.ndarray, outcome: str = "") -> MixedAnovaResult:
    """Completers only: rows with a missing pre or post value are dropped."""
    pre, post, group = np.asarray(pre, float), np.asarray(post, float), np.asarray(group)
    keep = ~(np.isnan(pre) | np.isnan(post))
    pre, post, group = pre[keep], post[keep], group[keep]
    levels = list(dict.fromkeys(group))
    if len(levels) != 2:
        raise ValueError("exactly two groups are required")
    d = post - pre
    ds = [d[group == g] for g in levels]
    ns = [len(x) for x in ds]
    n = sum(ns)
    df2 = n - 2
    sp2 = sum(((x - x.mean()) ** 2).sum() for x in ds) / df2          # pooled within-group variance of d

    diff = ds[0].mean() - ds[1].mean()
    f_int = diff ** 2 / (sp2 * (1 / ns[0] + 1 / ns[1]))
    c = (ds[0].mean() + ds[1].mean()) / 2
    f_time = c ** 2 / (sp2 * 0.25 * (1 / ns[0] + 1 / ns[1]))

    means = {g: (pre[group == g].mean(), pre[group == g].std(ddof=1), post[group == g].mean(),
                 post[group == g].std(ddof=1)) for g in levels}
    return MixedAnovaResult(
        outcome, dict(zip(levels, ns)), means,
        f_time, stats.f.sf(f_time, 1, df2), partial_eta_squared(f_time, 1, df2),
        f_int, stats.f.sf(f_int, 1, df2), partial_eta_squared(f_int, 1, df2), (1, df2))


def anova_table(wide: pd.DataFrame, outcomes: list[str], group_col: str = "group") -> pd.DataFrame:
    """``wide`` has ``<outcome>_pre`` and ``<outcome>_post`` columns. Adds BH q values."""
    rows = [mixed_anova_2x2(wide[f"{o}_pre"], wide[f"{o}_post"], wide[group_col], o).row() for o in outcomes]
    table = pd.DataFrame(rows)
    table["q_interaction"] = benjamini_hochberg(table["p_interaction"].tolist())
    return table


def benjamini_hochberg(pvalues: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q values, in input order."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, p[i] * m / (rank + 1))
        q[i] = running
    return q.tolist()


# --- baseline comparisons (Table 2) --------------------------------------------------------------
def _table_prob(t: np.ndarray) -> float:
    r, c, n = t.sum(1), t.sum(0), t.sum()
    log = (sum(math.lgamma(x + 1) for x in r) + sum(math.lgamma(x + 1) for x in c) - math.lgamma(n + 1)
           - sum(math.lgamma(x + 1) for x in t.flatten()))
    return math.exp(log)


def fisher_exact_rx2(table) -> float:
    """Two-sided exact test for an r x 2 table (Freeman-Halton), by full enumeration."""
    t = np.asarray(table, int)
    if t.shape[1] != 2:
        raise ValueError("table must have two columns (the two groups)")
    rows, col0 = t.sum(1), t[:, 0].sum()
    p_obs, total = _table_prob(t), 0.0

    def walk(i: int, remaining: int, first: list[int]):
        nonlocal total
        if i == len(rows) - 1:
            if 0 <= remaining <= rows[i]:
                a = np.array(first + [remaining])
                p = _table_prob(np.column_stack([a, rows - a]))
                if p <= p_obs * (1 + 1e-7):
                    total += p
            return
        for a in range(0, min(rows[i], remaining) + 1):
            walk(i + 1, remaining - a, first + [a])

    walk(0, col0, [])
    return min(1.0, total)


def baseline_test(table, method: str = "auto") -> dict:
    """Chi-square or Fisher's exact test "as appropriate".

    ``auto`` uses Fisher's exact test (two-sided) when any expected count is below 5,
    otherwise Pearson's chi-square without continuity correction.
    """
    t = np.asarray(table, int)
    chi2, p_chi, _, expected = stats.chi2_contingency(t, correction=False)
    use_fisher = method == "fisher" or (method == "auto" and (expected < 5).any())
    p = fisher_exact_rx2(t) if use_fisher else p_chi
    return {"test": "fisher" if use_fisher else "chi2", "p": float(p), "chi2": float(chi2), "p_chi2": float(p_chi),
            "min_expected": float(expected.min())}


# --- agreement ----------------------------------------------------------------------------
def cohen_kappa(a: list, b: list) -> dict:
    """Unweighted Cohen's kappa with an approximate 95% interval."""
    if len(a) != len(b) or not a:
        raise ValueError("label lists must be non-empty and the same length")
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    kappa = 1.0 if pe == 1 else (po - pe) / (1 - pe)
    se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2)) if pe < 1 else 0.0
    return {"kappa": kappa, "lo": kappa - 1.96 * se, "hi": kappa + 1.96 * se, "agreement": po, "n": n}
