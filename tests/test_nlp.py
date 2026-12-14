import numpy as np
import pytest

from mbinlp.nlp.embeddings import cosine_matrix, encode, similarity_summary
from mbinlp.nlp.emotions import emotion_profile, load_nrc
from mbinlp.nlp.evaluation import report
from mbinlp.nlp.preprocess import clean, tokens
from mbinlp.nlp.sentiment import SentimentModel, model_card_preprocess
from mbinlp.nlp.themes import theme_hits, theme_summary


def test_clean_and_tokens():
    assert clean("I don't sleep!! Exams... 2025") == "i dont sleep exams"
    assert tokens("Worried, TIRED") == ["worried", "tired"]


def test_themes_match_phrases_and_words():
    hits = theme_hits("Family expectations and exam deadlines made me anxious and tired.")
    assert hits["future"] == ["family expectations"]
    assert set(hits["academic"]) == {"exam", "deadlines"}
    assert hits["emotional"] == ["anxious"] and hits["lifestyle"] == ["tired"]
    s = theme_summary(["exam stress", "nothing here"])
    assert s["academic"]["responses"] == 1 and s["academic"]["share"] == 0.5


def test_nrc_profile(tmp_path):
    p = tmp_path / "nrc.txt"
    p.write_text("worry\tfear\t1\nworry\tsadness\t1\nworry\tjoy\t0\nhappy\tjoy\t1\n")
    lex = load_nrc(p)
    prof = emotion_profile("I worry, but I am happy", lex)
    assert prof["n_tokens"] == 6
    assert prof["fear"] == pytest.approx(1 / 6) and prof["joy"] == pytest.approx(1 / 6) and prof["anger"] == 0


class FakePipe:
    def __call__(self, texts):
        out = []
        for t in texts:
            neg = 0.8 if "lonely" in t else 0.1
            out.append([{"label": "negative", "score": neg}, {"label": "neutral", "score": 0.9 - neg},
                        {"label": "positive", "score": 0.1}])
        return out


def test_sentiment_wrapper_keeps_argmax_and_probs():
    m = SentimentModel(pipeline=FakePipe())
    rows = m.predict(["I felt lonely", "Classes were fine"])
    assert [r["label"] for r in rows] == ["negative", "neutral"]
    assert rows[0]["p_negative"] == 0.8
    assert model_card_preprocess("@ana see http://x.y") == "@user see http"


def test_report_undefined_class_and_macro():
    ref = ["neutral"] * 4 + ["negative"] * 2
    pred = ["neutral", "neutral", "neutral", "negative", "negative", "neutral"]
    r = report(ref, pred)
    assert r["per_class"]["positive"]["f1"] is None                # no positives anywhere
    assert r["classes_in_macro"] == ["negative", "neutral"]
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["macro_f1"] == pytest.approx((0.75 + 0.5) / 2)


def test_similarity_summary_with_stub_encoder():
    class Stub:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[1, 0], [1, 0.1], [0, 1], [0.1, 1]], float)

    sim = cosine_matrix(encode(["a", "b", "c", "d"], model=Stub()))
    s = similarity_summary(sim, ["MBI", "MBI", "PRP", "PRP"])
    assert s["within_MBI"] > 0.99 and s["within_PRP"] > 0.99 and s["between"] < 0.2
