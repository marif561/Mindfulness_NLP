# Checking the preprint's printed numbers

Preprints.org 202612.1436 v1, posted 14 December 2026. `tests/test_paper.py` runs these checks.

## What reproduces

* **Table 3.** Benjamini-Hochberg q values computed from the 19 printed interaction F
  statistics (df 1, 41) match all 19 printed q values. Effect sizes and p values agree with
  the F values within the rounding of F to two decimals.
* **Table 5.** All per-class metrics, accuracy (36/43 = 0.84) and macro-F1 (0.76).
* **Participant flow.** 80 - 5 - 8 = 67 randomized (36 + 31), 13 + 11 = 24 without post
  data, 23 + 20 = 43 completers, retention 43/67 = 64.2%. Table 2's counts give the 14 women
  and 37 single participants in Section 3.3.

## Table 2: baseline p values

The note says p values come from "the chi-square test or Fisher's exact test, as appropriate".
Recomputed from the printed counts:

| Variable | Printed | Matches | Two-sided value |
|---|---:|---|---:|
| Gender | 0.256 | one-sided Fisher | 0.324 (chi-square; all expected counts are 5 or more), 0.353 (Fisher) |
| Age | 0.050 | nothing found | 0.043 (chi-square and Freeman-Halton exact test agree) |
| Marital status | 0.127 | one-sided Fisher | 0.192 (Fisher; an expected count is under 5) |
| Education | 0.770 | Pearson chi-square | 0.961 (Fisher; the "Other" row has expected counts under 1) |

The age result matters most. At 0.043 the groups differed in age at the 0.05 level, while
Section 4.1 calls it "borderline (p = 0.050)". Age wasn't adjusted for in the analysis.

## Text and cross-references

* **Abstract.** "NLP classified most responses as neutral (80%) or negative (20%)." Those
  shares (34/43 and 9/43) are the human reference labels. The classifier labelled 33 neutral
  and 10 negative (76.7% and 23.3%).
* **Table 4.** Its caption says "by group", but it repeats Table 5's confusion matrix. The
  per-group distribution mentioned in Section 4.7 isn't shown.
* **Section 4.7** says the human annotations are "described in Section 3.7". They're in
  Section 3.6.3.
* **Section 4.5** points to Figure 2 for the distress changes and Figure 3 for effect sizes.
  Those are Figures 3 and 4. Section 4.6 says Figure 4 summarizes perceived benefits; that
  figure is the unnumbered conceptual model after it.
* **Placeholders.** "Table Y" in Section 4.3 and "Table S" in Section 4.7.
* **Citation style.** Section 3.7 cites "Braun and Clarke's [38]" in an author-year paper;
  reference 38 is the WHOQOL Group.
* **FFMQ-SF reliability.** Section 3.6.2 gives three alpha values (0.85, 0.82, 0.87) for
  two time points.
