"""Text cleaning for the lexicon and keyword analyses.

Lowercase, drop punctuation and non-alphabetic characters, then split into tokens.
Transformer models get the raw text instead, since they rely on casing, punctuation and
negation cues.
"""

from __future__ import annotations

import re

NON_ALPHA = re.compile(r"[^a-z\s]+")


def clean(text: str) -> str:
    text = str(text).lower().replace("’", "'")
    text = re.sub(r"(\w)'(\w)", r"\1\2", text)      # don't -> dont, keeps the word together
    return " ".join(NON_ALPHA.sub(" ", text).split())


def tokens(text: str) -> list[str]:
    return clean(text).split()
