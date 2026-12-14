"""Emotion features from the NRC Word-Emotion Association Lexicon (Mohammad and Turney, 2013).

The lexicon is free for research but not redistributed here. Download it from
https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm and pass the path of the
word-level file (``word<TAB>emotion<TAB>0/1`` per line).

Per response: count of tokens tied to each emotion, divided by the response's token count.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .preprocess import tokens

EMOTIONS = ("anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust")
POLARITY = ("negative", "positive")


def load_nrc(path: str | Path) -> dict[str, set[str]]:
    lexicon: dict[str, set[str]] = defaultdict(set)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 3 and parts[2] == "1":
            lexicon[parts[0].lower()].add(parts[1].lower())
    return dict(lexicon)


def emotion_profile(text: str, lexicon: dict[str, set[str]], categories=EMOTIONS + POLARITY) -> dict[str, float]:
    toks = tokens(text)
    counts = {c: 0 for c in categories}
    for t in toks:
        for c in lexicon.get(t, ()):
            if c in counts:
                counts[c] += 1
    n = len(toks)
    return {c: (v / n if n else 0.0) for c, v in counts.items()} | {"n_tokens": n}
