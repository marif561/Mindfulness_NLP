"""NLP analysis of the open-ended answers (Sections 3.6.3 and 4.7).

    python scripts/analyze_text.py --data examples/responses.csv --out results/
    python scripts/analyze_text.py --data ... --nrc NRC-Emotion-Lexicon-Wordlevel-v0.92.txt

Input columns: participant_id, group, question, text, and optionally reference_label
(positive, neutral or negative, from human annotators). Each question is analysed on its own.
Use --skip-models to run only the lexicon and keyword parts (no downloads).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from mbinlp.nlp.evaluation import report
from mbinlp.nlp.themes import theme_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--nrc", help="path to the NRC word-level emotion lexicon")
    ap.add_argument("--skip-models", action="store_true", help="skip the transformer and embedding models")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)

    sentiment = None
    if not args.skip_models:
        from mbinlp.nlp.sentiment import SentimentModel
        sentiment = SentimentModel()

    summary = {}
    for question, part in df.groupby("question", sort=False):
        texts = part["text"].astype(str).tolist()
        res = {"n": len(texts), "themes": theme_summary(texts)}

        if sentiment is not None:
            preds = sentiment.predict(texts)
            part = part.assign(**{k: [p[k] for p in preds] for k in preds[0]})
            res["predicted_distribution"] = part["label"].value_counts().to_dict()
            if "reference_label" in part:
                res["evaluation"] = report(part["reference_label"].tolist(), part["label"].tolist())
            from mbinlp.nlp.embeddings import cosine_matrix, encode, similarity_summary
            res["similarity"] = similarity_summary(cosine_matrix(encode(texts)), part["group"].tolist())

        if "reference_label" in part:
            res["reference_by_group"] = pd.crosstab(part["group"], part["reference_label"]).to_dict()

        if args.nrc:
            from mbinlp.nlp.emotions import emotion_profile, load_nrc
            lex = load_nrc(args.nrc)
            prof = pd.DataFrame([emotion_profile(t, lex) for t in texts])
            prof.insert(0, "group", part["group"].values)
            res["emotions_by_group"] = prof.drop(columns="n_tokens").groupby("group").mean().round(4).to_dict()

        part.to_csv(out / f"responses_{question}.csv", index=False)
        summary[question] = res
        print(f"\n== {question} ({len(texts)} responses)")
        for name, t in res["themes"].items():
            print(f"  theme {name:<10} {t['responses']:>3} responses  top: {', '.join(k for k, _ in t['top_keywords'])}")
        if "evaluation" in res:
            e = res["evaluation"]
            print(f"  sentiment accuracy {e['accuracy']:.2f} ({e['correct']}/{e['n']}), macro-F1 {e['macro_f1']:.2f}")

    (out / "text_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwritten to {out / 'text_summary.json'}")


if __name__ == "__main__":
    main()
