"""Keyword-based stress themes (Section 4.7).

The four themes come from the paper. Its full keyword list is in Supplementary Table S2,
which is not public, so the lists below start from the paper's own examples (deadlines,
exams, workload; anxiety, worry, feeling overwhelmed; fatigue, sleep disturbances,
disrupted routines; career uncertainty, family expectations) and add close variants.
Replace them with Table S2 to match the paper exactly.

Multi-word keywords are matched as phrases on cleaned text.
"""

from __future__ import annotations

import re

from .preprocess import clean

THEMES: dict[str, list[str]] = {
    "academic": ["deadline", "deadlines", "exam", "exams", "workload", "assignment", "assignments", "thesis",
                 "grades", "class", "classes", "course", "courses", "study", "studies", "research", "supervisor"],
    "emotional": ["anxiety", "anxious", "worry", "worried", "worries", "overwhelmed", "overwhelming", "stress",
                  "stressed", "sad", "lonely", "loneliness", "nervous", "fear", "afraid", "frustrated"],
    "lifestyle": ["fatigue", "tired", "exhausted", "sleep", "insomnia", "routine", "routines", "schedule",
                  "eating", "diet", "exercise", "time management"],
    "future": ["future", "career", "job", "jobs", "uncertain", "uncertainty", "family expectations",
               "expectations", "visa", "money", "finances", "graduate", "graduation"],
}


def _pattern(words: list[str]) -> re.Pattern:
    alts = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(alts) + r")\b")


PATTERNS = {name: _pattern(words) for name, words in THEMES.items()}


def theme_hits(text: str, patterns: dict[str, re.Pattern] = PATTERNS) -> dict[str, list[str]]:
    cleaned = clean(text)
    return {name: p.findall(cleaned) for name, p in patterns.items()}


def theme_summary(texts: list[str], patterns: dict[str, re.Pattern] = PATTERNS) -> dict[str, dict]:
    """For each theme: how many responses mention it, and the most frequent keywords."""
    out = {}
    for name, p in patterns.items():
        per_text = [p.findall(clean(t)) for t in texts]
        counts: dict[str, int] = {}
        for hits in per_text:
            for h in hits:
                counts[h] = counts.get(h, 0) + 1
        out[name] = {"responses": sum(bool(h) for h in per_text), "share": sum(bool(h) for h in per_text) / len(texts),
                     "top_keywords": sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]}
    return out
