# From News to Customer Reviews: Benchmarking Indonesian Text Summarization Models and Extracting Product Insights

**Live demo:** [indo-summarization-review-insights-by-danutirta.streamlit.app](https://indo-summarization-review-insights-by-danutirta.streamlit.app/) · **Models:**
[IndoBART](https://huggingface.co/Danyou7/indobart-v2-liputan6),
[IndoNanoT5](https://huggingface.co/Danyou7/indonanot5-base-liputan6),
[IndoBERT sentiment](https://huggingface.co/Danyou7/indobert-base-p1-smsa)

## Key results

Every number below comes from experiments in this repo (see `results/`).

- **Benchmark.** I fine-tuned IndoBART and IndoNanoT5 on 50K Liputan6 news articles (27%
  of the training data).
  - IndoNanoT5 reaches **36.6 ROUGE-Lsum**: +3.3 over the Lead-3 baseline, and about 1.4
    below the best published model.
  - All differences are significant (paired bootstrap).
- **ROUGE picks the wrong model.** In a blind human rating of 50 articles, factuality
  reverses the ROUGE ranking:

  | Lead-3 | IndoBART | IndoNanoT5 |
  |---:|---:|---:|
  | 5.00 | 4.66 | 4.24 |

  The model that rewrites the most also invents the most errors, for example wrong people,
  places and years.
- **Review insights.** The pipeline analyses 5,700 Google Play reviews of Tokopedia and
  SeaBank:
  - Tokopedia: 82% negative. Top complaints are failing promos and vouchers (18%), sellers,
    refunds, and the end of free shipping.
  - SeaBank: 70% positive. Top complaints are login and account verification, and an
    unavailable loan feature.
- **Domain shift.** On reviews, IndoBART copies the input in 54-65% of summaries, against
  22% on news. The sentiment model drops from 0.902 to 0.855 accuracy on hand-labelled app
  reviews.

## 1. Problem & Motivation

Indonesian has far fewer public summarization benchmarks and fine-tuned models than
English. Published results are also rarely checked beyond ROUGE. This project asks two
practical questions:

1. Which summarization method works best for Indonesian news when quality is judged by
   automatic metrics **and** by a human reading for factual errors?
2. Can such a model turn thousands of informal customer reviews into insights that a
   product team can act on, and what breaks when it moves from formal news to informal
   reviews?

The project has two stages:

- **Stage A: Benchmarking.** Compare extractive and abstractive summarization methods on Indonesian news with reference summaries.
- **Stage B: Application.** Summarize Google Play Store reviews per topic and sentiment
  with the Stage A models, producing product insights for non-technical readers.

## 2. Data

| Purpose | Dataset | Notes |
|---|---|---|
| Summarization (main) | Liputan6 (Koto et al., 2020) | Requested from the authors; non-commercial use only, not redistributed. 193,883 / 10,972 / 10,972 (canonical). See [EDA](reports/eda.md). |
| Sentiment | SmSA (IndoNLU), Apache-2.0 | 11,000 / 1,260 / 500 reviews, labelled negative / neutral / positive. Downloaded from GitHub at run time; no test text appears in train. |
| Reviews | Google Play Store (`google-play-scraper`) | Tokopedia and SeaBank, 5,000 newest reviews each (Nov 2026). Only text, stars, date, app version and helpful votes are kept; names, avatars and ids are dropped. Raw reviews are not committed. |

## 3. Methods

| Type | Method |
|---|---|
| Extractive baseline | Lead-3 |
| Extractive baseline | TextRank |
| Abstractive | IndoBART-v2 (`indobenchmark/indobart-v2`), fine-tuned |
| Abstractive | IndoNanoT5-base (`LazarusNLP/IndoNanoT5-base`), fine-tuned |

Both abstractive models are fine-tuned with Hugging Face `Seq2SeqTrainer` on Kaggle
(2x T4). Early stopping uses validation ROUGE-L, and test decoding uses beam search. They
are evaluated with:

- ROUGE and BERTScore;
- novel n-grams (how much a summary rewrites rather than copies);
- paired bootstrap tests;
- automatic error flags;
- a blind human rating.

**Stage B pipeline:**

1. Review scraping, without personal data.
2. Cleaning and slang normalisation.
3. Sentiment: IndoBERT fine-tuned on SmSA.
4. Topics: BERTopic with multilingual embeddings.
5. A summary per topic × sentiment group.
6. Hand checks of the sentiment labels and the summaries.

## 4. Results

Full analysis: [reports/evaluation.md](reports/evaluation.md). Every number comes from
[`results/evaluation/`](results/evaluation/), which `python -m src.run_evaluation` reproduces.

- **ROUGE:** F1 (0-100) from `rouge-score`, stemmer off. ROUGE-Lsum is summary-level
  ROUGE-L, the variant the official ROUGE script reports.
- **BERTScore:** F1 with `bert-base-multilingual-cased`, layer 9, lowercased.
- **CIs:** 95% bootstrap confidence intervals, 1,000 resamples.
- **Abstractive models:** both are fine-tuned on the same 50K-article subset of the
  cleaned train split and decoded with beam search (4 beams).

### Liputan6 canonical test (n = 10,972)

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum [95% CI] | BERTScore [95% CI] | Novel 3-grams % |
|---|---:|---:|---:|---:|---:|---:|
| **IndoNanoT5-base, fine-tuned** | **39.50** | **21.67** | **33.02** | **36.60** [36.30, 36.91] | **77.46** [77.36, 77.55] | 25.3 |
| IndoBART-v2, fine-tuned | 38.17 | 20.79 | 31.57 | 35.28 [34.98, 35.60] | 76.80 [76.70, 76.90] | 11.8 |
| Lead-3 | 35.86 | 19.64 | 28.42 | 33.34 [33.12, 33.57] | 75.60 [75.52, 75.67] | 0.0 |
| TextRank (top 3) | 28.58 | 13.54 | 22.32 | 26.37 [26.15, 26.58] | 73.36 [73.28, 73.43] | 5.3 |
| *Oracle (upper bound, uses the reference)* | *51.53* | *30.57* | *41.88* | *47.74* | *79.26* | *4.9* |
| *Human reference* | | | | | | *71.0* |

### Liputan6 xtreme test (n = 3,862)

The xtreme subset keeps only test pairs whose summary has at least 90% novel 4-grams
(Koto et al., 2020).

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | BERTScore |
|---|---:|---:|---:|---:|---:|
| **IndoNanoT5-base, fine-tuned** | **33.70** | **14.16** | **26.51** | **30.35** | **75.65** |
| IndoBART-v2, fine-tuned | 32.19 | 13.04 | 24.91 | 28.88 | 74.96 |
| Lead-3 | 30.72 | 12.55 | 22.43 | 27.74 | 73.90 |
| TextRank (top 3) | 25.45 | 9.04 | 18.57 | 22.95 | 72.29 |
| *Oracle* | *43.67* | *18.56* | *31.77* | *38.82* | *76.78* |

**Key findings**

- **The evaluation code is validated against the paper.** Without dateline removal, our
  scores match Koto et al. (2020), Table 4:
  - Lead-3 (canonical) and Oracle (canonical and xtreme): within 0.03 ROUGE.
  - BERTScore, cased: within 0.1.
- **On automatic metrics, both abstractive models beat every extractive baseline, and
  IndoNanoT5 is best** on all of them and on both test sets.
  - All pairwise differences are significant (paired bootstrap, p < 0.001).
  - IndoNanoT5 vs Lead-3: +3.3 ROUGE-Lsum [3.0, 3.5].
  - IndoNanoT5 vs IndoBART: +1.3 [1.0, 1.6].
- **Distance to the paper's best model.** IndoNanoT5 is about 1.4 ROUGE-L below
  BERTExtAbs-IndoBERT (36.60 vs 38.01). It used 27% of the training data and untuned
  hyperparameters.
- **Small but consistent gain over IndoBART.** IndoNanoT5 beats IndoBART on only 52% of
  articles. The abstractive models also fail badly more often than Lead-3 does: ROUGE-Lsum
  < 15 on 8-10% of articles, against 4%.
- **Removing the dateline** (`Liputan6 . com , <City> :`, never in summaries) adds about
  +1.3 ROUGE-Lsum to Lead-3. The same preprocessing is applied to every model.
- **Training curves differ.**
  - IndoBART's validation ROUGE-L peaked after epoch 1, so early stopping kept that
    checkpoint (100 min of training).
  - IndoNanoT5 improved through all 5 epochs (432 min, fp32), so more epochs might help it.
  - Hyperparameters are common defaults. Training ran on 2x T4 on Kaggle with an effective
    batch of 32.

## 5. Error Analysis & Qualitative Examples

Details and examples: [reports/evaluation.md](reports/evaluation.md#4-error-analysis).

- **Both models copy far more than humans do.** Human summaries have 71% novel trigrams,
  IndoNanoT5 25% and IndoBART 12%. **22% of IndoBART summaries** consist only of text
  copied from the article.
- **Wrong focus.** On feature stories that do not open with their main point, a model can
  summarise a side detail.
- **Wrong numbers that ROUGE cannot see.** IndoNanoT5 wrote a number that is not in the
  article in 0.13% of summaries. A manual check found 12 of these 14 to be real errors,
  such as "2001/2014" for "2001/2004". IndoBART never did this. In that example both models
  have almost the same ROUGE-Lsum (44.8 vs 44.1).
- **Truncation:** none to speak of (1 of 10,972 summaries).
- **Human evaluation reverses the ROUGE ranking on factuality.** 50 articles were rated
  blind, 1-5, by one rater.

  | System | Factuality | Relevance | Coherence | Fluency | Factuality ≤ 3 |
  |---|---:|---:|---:|---:|---:|
  | Lead-3 | **5.00** | **4.24** | **4.44** | 4.70 | 0% |
  | IndoBART-v2 | 4.66 | 4.04 | 4.34 | **4.92** | 10% |
  | IndoNanoT5-base | 4.24 | 4.02 | 4.24 | 4.56 | 22% |

  - Factuality differences are all significant (paired bootstrap); relevance and coherence
    are not.
  - IndoNanoT5's errors are wrong roles, people and places, and opinions stated as facts.
  - **The model with the best ROUGE is the least faithful.** For uses where correctness
    matters, ROUGE alone would pick the wrong model. Details:
    [reports/evaluation.md](reports/evaluation.md#5-human-evaluation).

## 6. Review Insights (Stage B) & Domain Shift

Full report: [reports/review_insights.md](reports/review_insights.md). The method takes
5,000 newest Google Play reviews per app, with no personal data kept, and runs them
through four steps:

1. Cleaning, including slang normalisation.
2. Sentiment: IndoBERT fine-tuned on SmSA. Test accuracy is 0.902 and macro-F1 0.866; on
   200 hand-labelled app reviews it drops to 0.855 and 0.761.
3. Topics: BERTopic.
4. A summary of each topic × sentiment group by the Stage A summarizers.

| | Tokopedia (marketplace) | SeaBank (digital bank) |
|---|---|---|
| Reviews analysed | 4,095 (Aug–Nov 2026) | 1,590 (21–29 Nov 2026) |
| Sentiment | **81.6% negative** | **70.4% positive** |
| Top complaints | promos/vouchers failing at checkout (18% of complaints); sellers & products (10%); refunds and balance withdrawal (11%); no more free shipping (7%) | login & account verification (22%); loan feature not available (25%); transfers/QRIS not received (5%) |
| Most praised | low prices, discounts, easy shopping | free and fast transfers, ease of use, safety |

**Domain shift (news → reviews).** IndoBART collapses into copying on reviews:

- 54-65% of its summaries are pure copies of the input reviews, against 22% on news.
- Only 2-4% of its trigrams are novel, against 12% on news.

IndoNanoT5 keeps its news behaviour (26-29% novel trigrams). Both models still
summarize mostly the first, most typical reviews instead of merging the whole group.

**Do the summaries represent each group?** All 57 groups were rated blind, 1-5:

- **IndoBART 4.56, IndoNanoT5 3.95**, a difference of +0.61 [0.39, 0.83].
- As on news, the copy-heavy model is the more faithful one.

## 7. Limitations

- **Reduced training.** Both models were fine-tuned on 50K of 187,820 cleaned training
  articles, with default hyperparameters. IndoNanoT5 had not converged.
- **Single-reference metrics.** ROUGE and BERTScore reward overlap with one reference. They
  penalise valid paraphrases and barely notice factual errors.
- **Lengths differ.** The extractive baselines are not length-matched: about 50 words,
  against about 26 for the models.
- **Lowercase models.** Both models only output lowercase text, so BERTScore is computed
  lowercased and cannot be compared with the paper's cased BERTScore.
- **One rater.** The human evaluation is done by a single rater (the author) on 50 articles.
- **Domain shift in Stage B.**
  - The summarizers were trained on news. On reviews they mostly reuse the most typical reviews.
  - The sentiment model was trained on SmSA (restaurant and place reviews), not app reviews.
  - Review samples cover different periods (3.5 months vs 8 days).
  - Topic names are the author's interpretation.

## 8. How to Reproduce

```bash
git clone https://github.com/Danyou7/indo-summarization-review-insights.git
cd indo-summarization-review-insights
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Data.** Request Liputan6 from the authors ([form](https://github.com/fajri91/sum_liputan6)),
put `liputan6_data.tar.gz` in `data/raw/`, then:

```bash
python -m src.data.liputan6                   # canonical -> data/processed/liputan6/
python -m src.data.liputan6 --config xtreme
```

**Extractive baselines.**

```bash
python -m src.run_extractive configs/lead3.yaml configs/lead3_keep_dateline.yaml configs/textrank.yaml configs/oracle.yaml
python -m src.run_extractive configs/lead3_xtreme.yaml configs/textrank_xtreme.yaml configs/oracle_xtreme.yaml
```

**Fine-tuning** (GPU; see `notebooks/03_finetune_indobart.ipynb` for the Kaggle setup).

```bash
python -m src.train_seq2seq configs/indobart.yaml   # also configs/indot5.yaml
```

**Evaluation.** This needs the predictions of all systems. The models write theirs in
`results/<name>/`. BERTScore takes about 2 h on a laptop CPU and is then cached.

```bash
python -m src.run_evaluation                  # -> results/evaluation/
python -m src.evaluation.human_eval make      # blind rating sheet for 50 articles
python -m src.evaluation.human_eval collect   # after rating
```

**Stage B: review insights.**

1. Fine-tune the sentiment model on a GPU with `notebooks/06a_finetune_sentiment.ipynb`.
   It uploads the model to the Hub.
2. Put `HF_TOKEN=...` in `.env`. The models are private on the Hub.
3. Run:

```bash
python -m src.reviews.scraper configs/reviews.yaml   # 5,000 newest reviews per app -> data/raw/reviews/
python -m src.run_reviews configs/reviews.yaml       # ~15 min on CPU -> results/reviews/
python -m src.reviews.human_eval make                # manual sentiment + summary checks
```

Re-scraping returns newer reviews, so the exact numbers will differ.

## 9. Demo & Models

- **Demo:** [https://indo-summarization-review-insights-by-danutirta.streamlit.app/](https://indo-summarization-review-insights-by-danutirta.streamlit.app/), on Streamlit Community Cloud. The app sleeps after 12 h
  without visitors; the first load can take a minute.
  - Tab 1 summarizes any Indonesian text with either model. It warns when the summary
    contains numbers that are not in the input.
  - Tab 2 shows the review insights.
- **Models** on the Hugging Face Hub, all for non-commercial research use because of the
  Liputan6 license (the sentiment model is MIT):

  | Model | Task | Main result |
  |---|---|---|
  | [Danyou7/indobart-v2-liputan6](https://huggingface.co/Danyou7/indobart-v2-liputan6) | News summarization | 35.28 ROUGE-Lsum; human factuality 4.66 / 5 |
  | [Danyou7/indonanot5-base-liputan6](https://huggingface.co/Danyou7/indonanot5-base-liputan6) | News summarization | 36.60 ROUGE-Lsum; human factuality 4.24 / 5 |
  | [Danyou7/indobert-base-p1-smsa](https://huggingface.co/Danyou7/indobert-base-p1-smsa) | 3-class sentiment | SmSA test accuracy 0.902, macro-F1 0.866 |

- **Run the demo locally:** `streamlit run app/streamlit_app.py`. A Docker setup for a
  Hugging Face Space is in `app/space/`; Docker Spaces need a paid plan.

## Repository Structure

```
configs/        experiment configs (YAML)
data/           raw/ and processed/ are gitignored; human_eval/ holds manual evaluation sheets
notebooks/      EDA, baselines, fine-tuning, evaluation, review insights
src/            reusable code: data, models, evaluation, reviews
results/        scores and raw predictions per experiment
reports/        written reports and figures
app/            Streamlit demo
```

## License

MIT, see [LICENSE](LICENSE).
