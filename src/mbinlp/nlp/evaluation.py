"""Classifier against human reference labels (Table 5).

Per-class precision, recall and F1 are reported for every label. A class with no reference
examples and no predictions has undefined metrics (shown as None). Macro-F1 averages only
the classes present in the reference labels, as in the paper.
"""

from __future__ import annotations

from .sentiment import LABELS


def confusion(reference: list[str], predicted: list[str], labels=LABELS) -> dict[str, dict[str, int]]:
    """rows: reference label, columns: predicted label."""
    m = {r: {p: 0 for p in labels} for r in labels}
    for r, p in zip(reference, predicted):
        m[r][p] += 1
    return m


def report(reference: list[str], predicted: list[str], labels=LABELS) -> dict:
    if len(reference) != len(predicted) or not reference:
        raise ValueError("need equal, non-empty label lists")
    cm = confusion(reference, predicted, labels)
    per_class = {}
    for c in labels:
        tp = cm[c][c]
        pred_c = sum(cm[r][c] for r in labels)
        ref_c = sum(cm[c].values())
        p = tp / pred_c if pred_c else None
        r = tp / ref_c if ref_c else None
        f1 = 2 * p * r / (p + r) if p is not None and r is not None and p + r else (0.0 if ref_c else None)
        per_class[c] = {"precision": p, "recall": r, "f1": f1, "support": ref_c, "predicted": pred_c}
    present = [c for c in labels if per_class[c]["support"] > 0]
    correct = sum(cm[c][c] for c in labels)
    return {
        "confusion": cm,
        "per_class": per_class,
        "accuracy": correct / len(reference),
        "correct": correct,
        "n": len(reference),
        "macro_f1": sum(per_class[c]["f1"] for c in present) / len(present),
        "classes_in_macro": present,
    }


def report_from_confusion(cm: dict[str, dict[str, int]], labels=LABELS) -> dict:
    """Same report, starting from a published confusion matrix."""
    ref, pred = [], []
    for r in labels:
        for p in labels:
            ref += [r] * cm.get(r, {}).get(p, 0)
            pred += [p] * cm.get(r, {}).get(p, 0)
    return report(ref, pred, labels)
