"""Three-way sentiment with cardiffnlp/twitter-roberta-base-sentiment-latest, not fine-tuned.

The label with the highest probability is kept. Probabilities are returned too, so the
tone of the narratives can be described rather than only counted.
"""

from __future__ import annotations

import re

MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"
LABELS = ("negative", "neutral", "positive")


def model_card_preprocess(text: str) -> str:
    """The model card's own step: mask user handles and links. Casing and punctuation stay."""
    text = re.sub(r"@\w+", "@user", str(text))
    return re.sub(r"http\S+", "http", text)


class SentimentModel:
    def __init__(self, model_id: str = MODEL_ID, device: int | str | None = None, pipeline=None):
        if pipeline is None:
            from transformers import pipeline as hf_pipeline

            pipeline = hf_pipeline("text-classification", model=model_id, top_k=None, truncation=True,
                                   device=device)
        self.pipe = pipeline

    def predict(self, texts: list[str]) -> list[dict]:
        """One dict per text: label plus a probability for each of the three classes."""
        outputs = self.pipe([model_card_preprocess(t) for t in texts])
        rows = []
        for scores in outputs:
            probs = {s["label"].lower(): float(s["score"]) for s in scores}
            rows.append({"label": max(probs, key=probs.get), **{f"p_{k}": probs.get(k, 0.0) for k in LABELS}})
        return rows
