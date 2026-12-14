<div align="center">

# Mindfulness NLP

**Analysis code for a mixed-methods pilot RCT of a web-based mindfulness program for international students**

[![tests](https://github.com/marif561/Mindfulness_NLP/actions/workflows/ci.yml/badge.svg)](https://github.com/marif561/Mindfulness_NLP/actions/workflows/ci.yml)
[![Preprint](https://img.shields.io/badge/Preprints.org-202612.1436-1f6feb)](https://doi.org/10.20944/preprints202612.1436.v1)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Fatima Uroosa, Edgardo Manuel Felipe Riverón, Muhammad Arif, Grigori Sidorov, Rolando Quintero Tellez<br>
Center for Computing Research (CIC), Instituto Politécnico Nacional, Mexico City · School of Medicine, Yale University

</div>

International students in Mexico were randomized to an 8-week web-based mindfulness program (MBI, n = 36) or an active control, a progressive relaxation program with a self-compassion part (PRP, n = 31). Distress, self-compassion, mindfulness and quality of life were measured before and after, and the students' open-ended answers were read by people and by an exploratory NLP pipeline.

This repository holds the analysis: questionnaire scoring, the mixed ANOVAs with FDR correction, the baseline comparisons, and the NLP steps (sentiment, its check against human labels, emotion words, stress themes and sentence embeddings).

## What the study found

![DASS-21 before and after, by group](assets/distress_pre_post.png)

Distress went down in both groups. The only distress outcome with a significant time × group interaction was depression (q = .043), and the bigger drop was in the **relaxation group**, which also started higher. The mindfulness program did not beat the active control on distress.

![Interaction effect sizes for the 19 outcomes](assets/interaction_effects.png)

Seven of 19 interactions survive FDR correction. Five of them reflect larger change in the PRP group: depression, self-kindness, self-judgment, over-identification and acting with awareness. Two lean towards the MBI group. Observing rose only with mindfulness training (2.37 to 2.50, against 2.73 to 2.09), and non-judging fell less with it. Quality of life improved about equally in both groups.

Several of those outcomes already differed at baseline, so some of these interactions may partly be regression to the mean. The paper says so too.

In the open-ended answers, people labelled 34 of 43 responses neutral and 9 negative. The off-the-shelf sentiment model agreed on 36 of 43 (accuracy 0.84, macro-F1 0.76), and was weaker on negative answers (F1 0.63). The recurring stress themes were academic pressure, emotional distress, disrupted routines and worry about the future.

## Quick start

```bash
git clone https://github.com/marif561/Mindfulness_NLP.git
cd Mindfulness_NLP
pip install -e ".[nlp,figures,dev]"

python scripts/make_synthetic.py --out examples/          # synthetic data in the study's shape
python scripts/analyze_outcomes.py --data examples/questionnaires.csv --out results/
python scripts/baseline_table.py --data examples/demographics.csv
python scripts/analyze_text.py --data examples/responses.csv --out results/ \
    --nrc NRC-Emotion-Lexicon-Wordlevel-v0.92.txt
python scripts/check_paper.py                              # recompute the paper's printed numbers
```

**The participant data is not in this repository.** `make_synthetic.py` writes invented data with the same columns and group sizes so every script can be run and tested. Results on it mean nothing. See [data format](#data-format) to run the analysis on real data.

## What each step does

| Step | Paper | Here |
|---|---|---|
| Scoring | DASS-21 as mean item scores (0 to 3); SCS with the three negative subscales reversed; FFMQ-SF mean item scores; WHOQOL-BREF domains on 0 to 100 | `scoring.py`, item keys in `configs/scales.yaml` |
| Reliability | Cronbach's alpha per subscale | `scoring.cronbach_alpha`, written to `alphas.csv` |
| Outcomes | 2 × 2 mixed ANOVA (time within, group between), completers only, partial eta squared | `stats.mixed_anova_2x2`, checked against statsmodels type III |
| Multiple testing | Benjamini–Hochberg q over the 19 interactions | `stats.benjamini_hochberg` |
| Baseline | chi-square or Fisher's exact test, as appropriate | `stats.baseline_test`: two-sided Fisher (exact r × 2) when an expected count is under 5 |
| Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` on raw text, no fine-tuning, top label kept | `nlp/sentiment.py` |
| Check against people | per-class P, R, F1; macro-F1 over classes present; Cohen's kappa | `nlp/evaluation.py`, `stats.cohen_kappa` |
| Emotions | NRC Emotion Lexicon counts divided by response length | `nlp/emotions.py` |
| Themes | stress keywords grouped into four themes | `nlp/themes.py` |
| Embeddings | `all-mpnet-base-v2` cosine similarity, description only | `nlp/embeddings.py` |

With two time points, the mixed ANOVA reduces exactly to tests on each person's change score: the interaction is a one-way ANOVA on the changes, and the time effect tests the unweighted mean change against zero. This gives the same F values as SPSS's repeated-measures GLM with type III sums of squares, and a test checks it against statsmodels.

## Checking the paper's numbers

`scripts/check_paper.py` and `tests/test_paper.py` recompute everything the preprint prints enough detail for:

* **Table 3.** All 19 FDR q values come out exactly from the printed F statistics, and every effect size and p value agrees within the rounding of F.
* **Table 5.** Precision, recall, F1, accuracy and macro-F1 all reproduce from the confusion matrix.
* **Participant flow and demographics.** 80 assessed, 67 randomized, 43 completers, retention 64.2%, and the Table 2 counts add up.
* **Table 2 baseline p values.** Only one of four reproduces with a standard two-sided test. Gender (0.256) and marital status (0.127) match one-sided Fisher tests; the two-sided values are 0.324 and 0.192. Age gives 0.043, not 0.050, by both chi-square and exact test. That is below 0.05, while the paper calls it borderline.

These and a few smaller points (figure and section cross-references, two placeholder table names, the abstract's sentiment percentages) are listed in [paper_data/ERRATA.md](paper_data/ERRATA.md).

## Data format

**Questionnaires** (`--data` of `analyze_outcomes.py`): one row per participant and time point.

| Column | Content |
|---|---|
| `participant_id` | any id |
| `group` | `MBI` or `PRP` |
| `time` | `pre` or `post` |
| `dass_1` ... `dass_21` | 0 to 3 |
| `scs_1` ... `scs_26` | 1 to 5 |
| `ffmq_1` ... `ffmq_24` | 1 to 5 |
| `whoqol_1` ... `whoqol_26` | 1 to 5 |

**Open-ended answers** (`analyze_text.py`): `participant_id`, `group`, `question`, `text`, and optionally `reference_label` (positive, neutral or negative). Each question is analysed separately.

**Demographics** (`baseline_table.py`): one row per completer with `group` and the variables to compare.

## Before using this on real data

* **FFMQ-SF item key.** `configs/scales.yaml` marks it unverified. Check the item order and reversed items against the form you used. Scoring warns until you set `verified: true`.
* **WHOQOL-BREF "overall".** Taken here as items 1 and 2. Change it if the paper's overall score was computed differently.
* **Stress keywords.** The paper's full list is in Supplementary Table S2, which isn't public. `nlp/themes.py` starts from the examples in the text. Swap in Table S2 to match the paper.
* **NRC lexicon.** Free for research, but download it yourself from Saif Mohammad's site.

## Tests

```bash
pytest -q
```

26 tests, no data or model downloads needed. They cover:

* scoring keys and reversals, and Cronbach's alpha;
* the mixed ANOVA, checked against statsmodels;
* the FDR, exact-test and kappa code;
* the NLP steps, with a stand-in sentiment model and encoder;
* the scripts end to end on synthetic data;
* every paper check listed above.

## Layout

```
src/mbinlp/
  scoring.py        questionnaire scoring and Cronbach's alpha
  stats.py          mixed ANOVA, BH FDR, baseline tests, Cohen's kappa
  nlp/
    preprocess.py   cleaning for lexicon and keyword steps
    sentiment.py    RoBERTa sentiment, probabilities kept
    evaluation.py   per-class metrics against human labels
    emotions.py     NRC emotion profiles
    themes.py       stress-theme keywords
    embeddings.py   sentence embeddings and similarity summary
configs/scales.yaml item keys
scripts/            make_synthetic, analyze_outcomes, baseline_table, analyze_text, check_paper, make_figures
paper_data/         Tables 2, 3 and 5, participant flow, ERRATA.md
tests/
```

## Limitations

This was a small pilot: 43 completers from one university, 35.8% attrition, analysed as completers only, and not powered for group differences. Baseline imbalances weren't adjusted for. The two programs differed in contact time and shared components, so specific effects can't be separated from general ones. The NLP part is descriptive only, given 43 short answers.

## Citation

```bibtex
@article{uroosa2026mindfulness,
  title   = {A Mixed-Methods Pilot Randomized Controlled Trial of a Web-Based Mindfulness Intervention
             Among International Students: Integrating Natural Language Processing},
  author  = {Uroosa, Fatima and Felipe River{\'o}n, Edgardo Manuel and Arif, Muhammad and
             Sidorov, Grigori and Quintero Tellez, Rolando},
  journal = {Preprints},
  year    = {2026},
  doi     = {10.20944/preprints202612.1436.v1}
}
```

## License

Code under MIT, see [LICENSE](LICENSE). The questionnaires, models and NRC lexicon keep their own terms.
