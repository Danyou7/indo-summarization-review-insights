# Evaluation: Indonesian news summarization on Liputan6

This report compares five systems on the two Liputan6 test sets (Koto et al., 2020):

- Extractive: **Lead-3** and **TextRank**, plus the **Oracle** upper bound, which picks
  sentences using the reference.
- Abstractive: **IndoBART-v2** and **IndoNanoT5-base**, both fine-tuned on the same
  50K-article subset of the cleaned train split.

Every number comes from `results/evaluation/` and is reproduced by
`python -m src.run_evaluation`. Code and figures are in `notebooks/05_evaluation.ipynb`.

**In short:**

- **Automatic metrics** (ROUGE, BERTScore): IndoNanoT5 > IndoBART > Lead-3 > TextRank,
  and every difference is significant.
- **Human factuality rating** (50 articles): Lead-3 (5.00) > IndoBART (4.66) >
  IndoNanoT5 (4.24), also all significant.

The model that rewrites the most scores best on overlap with the reference, but it gets the
most facts wrong.

## 1. Setup

| Item | Choice |
|---|---|
| Test sets | canonical (n = 10,972) and xtreme (n = 3,862). Xtreme keeps only pairs whose summary has ≥ 90% novel 4-grams. |
| ROUGE | `rouge-score` F1, stemmer off. ROUGE-Lsum is summary-level ROUGE-L, the variant the official script reports. |
| BERTScore | F1, `bert-base-multilingual-cased`, layer 9, no rescaling, as in the paper. Both sides are **lowercased**, because the fine-tuned models only output lowercase. |
| Significance | 95% percentile bootstrap CIs and paired bootstrap tests (Koehn, 2004), 1,000 resamples, seed 42. |
| Abstractiveness | % of summary n-grams (n = 1..3) that are not in the article. Uses the ROUGE tokenizer. |
| Decoding | Beam search with 4 beams and `no_repeat_ngram_size` 3. Nothing was tuned on the test sets. |

**Validation of the evaluation code against the paper.** Without dateline removal, our
scores reproduce Koto et al. (2020), Table 4:

| Check | Ours | Paper |
|---|---:|---:|
| Lead-3, canonical, ROUGE-1 / 2 / Lsum | 34.48 / 18.83 / 32.05 | 34.49 / 18.84 / 32.06 |
| Oracle, canonical, ROUGE-1 / 2 / Lsum | 51.53 / 30.57 / 47.74 | 51.54 / 30.56 / 47.75 |
| Oracle, xtreme, ROUGE-1 / 2 / Lsum | 43.67 / 18.56 / 38.82 | 43.69 / 18.57 / 38.84 |
| BERTScore (cased), Lead-3 / Oracle, canonical | 74.36 / 79.34 | 74.31 / 79.24 |

The novel n-gram rates of the reference summaries are also close: 16.0 / 51.9 / 71.2
with whitespace tokens, against 16.2 / 52.5 / 71.8 in the paper (Table 1). With the
ROUGE tokenizer they are 16.9 / 51.5 / 71.0. The ROUGE tokenizer drops punctuation,
so it is the fairer choice for model outputs that write "riau." instead of "riau .".

## 2. Results

![ROUGE-Lsum and BERTScore with 95% CIs](figures/eval_scores.png)

**Canonical test (n = 10,972).** 95% CIs are shown in brackets.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | BERTScore |
|---|---:|---:|---:|---:|---:|
| TextRank | 28.58 | 13.54 | 22.32 | 26.37 [26.15, 26.58] | 73.36 [73.28, 73.43] |
| Lead-3 | 35.86 | 19.64 | 28.42 | 33.34 [33.12, 33.57] | 75.60 [75.52, 75.67] |
| IndoBART-v2 | 38.17 | 20.79 | 31.57 | 35.28 [34.98, 35.60] | 76.80 [76.70, 76.90] |
| **IndoNanoT5-base** | **39.50** | **21.67** | **33.02** | **36.60** [36.30, 36.91] | **77.46** [77.36, 77.55] |
| *Oracle (upper bound)* | *51.53* | *30.57* | *41.88* | *47.74* | *79.26* |

**Xtreme test (n = 3,862)**

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | BERTScore |
|---|---:|---:|---:|---:|---:|
| TextRank | 25.45 | 9.04 | 18.57 | 22.95 | 72.29 |
| Lead-3 | 30.72 | 12.55 | 22.43 | 27.74 | 73.90 |
| IndoBART-v2 | 32.19 | 13.04 | 24.91 | 28.88 | 74.96 |
| **IndoNanoT5-base** | **33.70** | **14.16** | **26.51** | **30.35** | **75.65** |
| *Oracle (upper bound)* | *43.67* | *18.56* | *31.77* | *38.82* | *76.78* |

**Paired bootstrap tests.** A − B is the mean difference, with its 95% CI in brackets.
Every difference is significant: its CI excludes 0, and p < 0.001 on every metric and
both test sets (see `results/evaluation/significance_*.csv`).

| A − B | ROUGE-Lsum, canonical | BERTScore, canonical | ROUGE-Lsum, xtreme | BERTScore, xtreme |
|---|---|---|---|---|
| IndoNanoT5 − IndoBART | +1.32 [1.04, 1.60] | +0.66 [0.56, 0.75] | +1.47 [1.11, 1.84] | +0.69 [0.58, 0.81] |
| IndoNanoT5 − Lead-3 | +3.26 [2.99, 3.51] | +1.86 [1.78, 1.95] | +2.62 [2.27, 2.96] | +1.75 [1.63, 1.86] |
| IndoBART − Lead-3 | +1.94 [1.69, 2.18] | +1.20 [1.12, 1.28] | +1.14 [0.82, 1.47] | +1.06 [0.95, 1.17] |
| Lead-3 − TextRank | +6.97 [6.73, 7.22] | +2.24 [2.15, 2.33] | +4.79 [4.46, 5.11] | +1.61 [1.49, 1.72] |

### Findings

1. **On the automatic metrics, both abstractive models beat every extractive baseline, and
   IndoNanoT5 is best** on all metrics and both test sets. ROUGE and BERTScore rank the
   systems in the same order. The human evaluation (Section 5) reverses this ranking on
   factuality.
2. **Better on average, not on every article.** IndoNanoT5 beats Lead-3 on 61.5% of
   canonical articles (IndoBART: 59.3%). It beats IndoBART on only 52.0%. Its lead over
   IndoBART is small but consistent.
3. **The abstractive models are less predictable.** Their per-article ROUGE-Lsum has a
   standard deviation of 16.0, against 11.7 for Lead-3. They also score below 15 more
   often (IndoBART 9.5%, IndoNanoT5 7.8%, Lead-3 4.3%). Lead-3 rarely fails badly, because
   news articles put the key facts first.
   ![Per-article ROUGE-Lsum](figures/eval_rouge_distribution.png)
4. **Xtreme is harder for everyone.** ROUGE-Lsum drops by about 6 points for every system.
   The gap between IndoNanoT5 and Lead-3 shrinks slightly (+3.3 → +2.6), but the ranking
   does not change.
5. **Distance to the published state of the art.** The best model in Koto et al. (2020),
   BERTExtAbs with IndoBERT, reaches 41.08 / 22.85 / 38.01 (R1 / R2 / RL) on canonical.
   IndoNanoT5 reaches 39.50 / 21.67 / 36.60, about 1.4 points lower, while training on
   27% of the training data with untuned hyperparameters. BERTScore cannot be compared
   with the paper, because our BERTScore is lowercased and the paper's is cased.

## 3. Abstractiveness and length

![Novel n-grams](figures/eval_novel_ngrams.png)

| Canonical test | Novel 1-grams % | Novel 2-grams % | Novel 3-grams % | Words | Summary / article length |
|---|---:|---:|---:|---:|---:|
| Reference (human) | 16.9 | 51.5 | 71.0 | 23.4 | 0.14 |
| Lead-3 | 0.0 | 0.0 | 0.0 | 50.3 | 0.31 |
| TextRank | 0.0 | 2.5 | 5.3 | 55.1 | 0.34 |
| Oracle | 0.0 | 2.3 | 4.9 | 34.6 | 0.22 |
| IndoBART-v2 | 0.7 | 6.2 | 11.8 | 27.2 | 0.17 |
| IndoNanoT5-base | 2.5 | 14.3 | 25.3 | 25.7 | 0.16 |

- **Both models are far more extractive than the human summaries.** Humans write 71% new
  trigrams; IndoBART writes 12% and IndoNanoT5 writes 25%.
- **IndoNanoT5 rewrites about twice as much as IndoBART.** That is part of why it scores higher.
- **The models match the human summary length** (about 26 words). The extractive methods
  are twice as long, so their ROUGE scores are not length-matched. This favours them on
  recall and penalises them on precision. The comparison is therefore not perfectly fair
  in either direction.

## 4. Error analysis

`src/evaluation/error_analysis.py` flags each summary automatically. The flags help find
examples; only the human evaluation (Section 5) measures factuality.

| Canonical test | Full copy % | New number % | Truncated % | Any new content word % |
|---|---:|---:|---:|---:|
| Reference (human) | 0.04 | 1.69 | 0.00 | 93.3 |
| IndoBART-v2 | **21.91** | 0.00 | 0.00 | 16.4 |
| IndoNanoT5-base | 5.04 | **0.13** | 0.01 | 41.8 |

The flags mean:

- **Full copy:** every trigram of the summary appears in the article.
- **New number:** the summary contains a number that is not in the article.
- **Any new content word:** at least one non-stopword is not in the article.

Xtreme gives the same picture (`results/evaluation/errors_xtreme.csv`).

### 4.1 Over-copying (IndoBART)

**22% of IndoBART summaries are copied text.** Every trigram in them appears in the article.

*Example (id 13019).* The article opens with three sentences on the new Riau police chief.
The first says he vows to stamp out timber smuggling; the second covers reforestation
funds; the third names him.

- Reference: *"Kapolda Riau baru Brigjen Pol. Johny Yodjana bertekad memberantas pelaku
  penyelundupan kayu di Riau. Ia berjanji akan menindak tegas pelaku tanpa pandang bulu."*
- IndoBART (RLsum 30.4) copies the second sentence and a later one: *"polda riau akan
  memberangus menipulasi dana reboisasi dan iuran hasil hutan. pelaku tindak kriminal yang
  kerap menjarah kayu di riau akan ditindak tegas."* The source's typo "menipulasi" is kept.
- IndoNanoT5 (RLsum 42.6) paraphrases the main point: *"polda riau akan menindak pelaku
  penyelundupan kayu yang kerap terjadi di riau. ..."*

### 4.2 Wrong focus

When an article does not open with its main point, the models can pick a side detail.

*Example (id 15627).* This is a feature story. Its main point is that an exhibition
in Jakarta expresses peace and religious harmony through flower arrangements and
carved stones. The article starts with general remarks.

- Lead-3 (RLsum 47.4) and IndoNanoT5 (51.9) both capture the main point.
- IndoBART (RLsum 14.5) copies a detail from the middle of the article about one painting:
  *"pameran yang berlangsung sejak kemarin itu menampilkan sejumlah karya seni. misalnya,
  sebuah lukisan yang menggambarkan kerukunan hidup antarumat beragama ..."*

### 4.3 Wrong numbers: errors that ROUGE does not see

IndoBART never introduced a number that is not in the article. IndoNanoT5 did so in 14
canonical summaries (0.13%). Checking all 14 by hand:

- **12 are real errors**: wrong years, amounts, times or counts.
- 1 is harmless: "3" written for the article's "tiga".
- 1 is unclear.

The rate is low, but these are exactly the errors a reader cannot detect.

| id | Article says | IndoNanoT5 wrote |
|---|---|---|
| 24783 | periode 2001/2004 | periode 2001/**2014** |
| 14633 | sebelum 1999 | sebelum **2099** |
| 15446 | 19 Oktober 1971 | 19 oktober **2010** |

In id 24783, IndoBART and IndoNanoT5 write almost the same summary and get almost the
same ROUGE-Lsum (44.8 vs 44.1). Only IndoNanoT5's has the wrong election period. **ROUGE
barely changes when a fact is wrong.** This is the main reason a human evaluation is needed.

A likely cause, not verified here, is that the T5 tokenizer splits numbers into
sub-word pieces that the model can recombine wrongly.

### 4.4 Other checks

- **Truncation:** almost none. The output was cut off once in 10,972 summaries
  (IndoNanoT5). The 80-token target limit is enough.
- **Repetition:** some content word occurs 3 or more times in:
  - IndoBART: 9.6% of summaries
  - IndoNanoT5: 7.7%
  - human references: 6.1%, mostly names repeated across two sentences

  `no_repeat_ngram_size=3` blocks repeated phrases, so this flag mainly catches repeated
  names. These cases were not checked one by one.
- **Lowercase output:** both base models are uncased, so the summaries lose capitalisation
  of names and acronyms (for example "dpr", "tni").

## 5. Human evaluation

### Setup

- **Sample:** 50 random canonical-test articles (seed 42).
- **Systems:** Lead-3, IndoBART and IndoNanoT5, shown in random order as A/B/C. All
  summaries are lowercased.
- **Criteria:** factuality, relevance, coherence and fluency, each rated 1–5 by one rater
  (the author).
- **Instructions:** `data/human_eval/README.md`.
- **Data:** scores and the rater's notes, without article text, are in
  `data/human_eval/ratings.csv`. Summary tables are in `results/evaluation/human_eval_*.csv`.

### Scores

| System | Factuality | Relevance | Coherence | Fluency | Factuality ≤ 3 |
|---|---:|---:|---:|---:|---:|
| Lead-3 | **5.00** | **4.24** | **4.44** | 4.70 | 0% |
| IndoBART-v2 | 4.66 | 4.04 | 4.34 | **4.92** | 10% |
| IndoNanoT5-base | 4.24 | 4.02 | 4.24 | 4.56 | **22%** |

Paired bootstrap tests (95% CI, 1,000 resamples):

| Criterion | Result |
|---|---|
| Factuality | **Lead-3 > IndoBART > IndoNanoT5**, every difference significant. Lead-3 − IndoNanoT5 is +0.76 [0.48, 1.08]; IndoBART − IndoNanoT5 is +0.42 [0.12, 0.76]. |
| Relevance | No significant difference. All CIs include 0, although Lead-3 is about 0.2 ahead. |
| Coherence | No significant difference. |
| Fluency | IndoBART is significantly more fluent than Lead-3 (+0.22) and IndoNanoT5 (+0.36). |

### Findings

**The human ranking on factuality is the reverse of the ROUGE ranking.** IndoNanoT5 has
the highest ROUGE and BERTScore, yet it gets the most facts wrong.

**IndoNanoT5's errors.** The rater's notes show:

- **Wrong roles and entities:**
  - the person replaced and the replacement are swapped;
  - a different person is said to be caught;
  - the wrong police headquarters or toll gate is named.
- **Opinion stated as fact.** Claims, hopes and rumours appear without saying who made
  them.
- **Garbled sentences**, such as a president "proposing to" herself.

**IndoBART's errors are milder.** It rewrites less, so it has fewer chances to go wrong:

- dangling references such as "petasan itu" or "masalah tersebut";
- an occasional wrong referent;
- one reversed fact.

**Lead-3 never makes a factual error.** It copies sentences, but it is cut at arbitrary
points (names truncated after initials) and keeps filler such as "[ baca : ... ]".

**Abstractiveness costs faithfulness.** This matches the automatic flags in Section 4.3:
- IndoNanoT5 writes the most new text (25% novel trigrams).
- It is the only system that introduced wrong numbers.
- It has the most factual errors in this sample.

**For an application where correctness matters, the higher-ROUGE model is not the better
choice.** ROUGE alone would have picked the least faithful system.

**Caveats:**
- There is one rater and 50 articles, so this shows tendencies.
- Blinding is imperfect: Lead-3 is recognisable by its length and original casing patterns.

## 6. Limitations

- **Reduced training.** Both models were trained on 50K of 187,820 cleaned training
  articles, with common default hyperparameters and no tuning.
  - IndoNanoT5 was still improving at its last epoch, so more training might help it.
  - IndoBART peaked after one epoch.
- **ROUGE and BERTScore measure overlap with a single reference.** A correct summary that
  uses other words is penalised, and a wrong fact is barely penalised (Section 4.3).
- **The extractive baselines are not length-matched**: about 50 words, against about 26 for
  the models and 23 for the references.
- **The error flags are heuristics.** "New number" misses errors such as a wrong number
  that also appears elsewhere in the article. "New content word" mixes paraphrases with
  hallucinations.
- **Human evaluation is done by one rater**, the author, on 50 articles. It shows
  tendencies, not inter-annotator agreement. Blinding is imperfect, because Lead-3 is
  recognisable by its length.
- **Lowercased BERTScore** is not comparable with the cased BERTScore in the paper.
