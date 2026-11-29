# From News to Customer Reviews: Benchmarking Indonesian Text Summarization Models and Extracting Product Insights

> **Status:** work in progress. Results below will be filled in only from experiments actually run (see `results/`).

## 1. Problem & Motivation

<!-- TODO: why Indonesian summarization is under-served; why customer reviews are a useful real-world application. -->

The project has two stages:

- **Stage A: Benchmarking.** Compare extractive and abstractive summarization methods on Indonesian news with reference summaries.
- **Stage B: Application.** Use the best Stage A model to summarize Google Play Store reviews per topic and sentiment, producing product insights for non-technical readers.

## 2. Data

| Purpose | Dataset | Notes |
|---|---|---|
| Summarization (main) | Liputan6 (Koto et al., 2020) | Requested from the authors; non-commercial use only, not redistributed. 193,883 / 10,972 / 10,972 (canonical). See [EDA](reports/eda.md). |
| Summarization (backup) | IndoSum | TODO |
| Sentiment | SmSA (IndoNLU) | TODO |
| Reviews | Google Play Store (`google-play-scraper`) | TODO: apps, number of reviews, anonymization |

## 3. Methods

| Type | Method |
|---|---|
| Extractive baseline | Lead-3 |
| Extractive baseline | TextRank |
| Abstractive | IndoBART (fine-tuned) |
| Abstractive | IndoT5 (fine-tuned) |

**Stage B pipeline:** review preprocessing → sentiment (IndoBERT, SmSA) → topics (BERTopic) → summary per topic × sentiment.

## 4. Results

### Liputan6 canonical test (n = 10,972)

ROUGE F1 (0-100) from `rouge-score`, stemmer off. ROUGE-Lsum is summary-level ROUGE-L,
the variant the official ROUGE script reports. Sources: [`results/extractive_baselines.csv`](results/extractive_baselines.csv),
[`results/indobart/scores.json`](results/indobart/scores.json), [`results/indot5/scores.json`](results/indot5/scores.json).
Abstractive models are fine-tuned on the same 50K-article subset of the cleaned train split and decoded with beam search (4 beams).

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---:|---:|---:|---:|
| IndoNanoT5-base, fine-tuned | **39.50** | **21.67** | **33.02** | **36.60** |
| IndoBART-v2, fine-tuned | 38.17 | 20.79 | 31.57 | 35.28 |
| Lead-3 | 35.86 | 19.64 | 28.42 | 33.34 |
| Lead-3, dateline kept (ablation) | 34.48 | 18.83 | 27.31 | 32.05 |
| TextRank (top 3) | 28.58 | 13.54 | 22.32 | 26.37 |
| *Oracle (upper bound, uses the reference)* | *51.53* | *30.57* | *41.88* | *47.74* |

- **Pipeline check:** our Lead-3 (dateline kept) and Oracle scores match Koto et al. (2020),
  Table 4, within 0.01 points (paper: 34.49 / 18.84 / 32.06 and 51.54 / 30.56 / 47.75).
- **Removing the dateline** (`Liputan6 . com , <City> :`, which summaries never contain)
  adds about +1.3 ROUGE-Lsum to Lead-3. The same preprocessing is applied to every model.
- **TextRank is far below Lead-3** on news. 56% of oracle sentences are among the first three
  (see [EDA](reports/eda.md)). On validation, TextRank beats Lead-3 on ROUGE-1 in only 29.3% of articles.

- **Both abstractive models beat Lead-3.** IndoNanoT5 is best: +3.6 ROUGE-1 and +3.3 ROUGE-Lsum over
  Lead-3, and +1.3 ROUGE-Lsum over IndoBART. Significance tests follow in the evaluation phase.
- **Training curves differ.** IndoBART's validation ROUGE-L peaked after epoch 1 (28.16), so early
  stopping kept that checkpoint (3 epochs, 100 min). IndoNanoT5 improved slowly through all 5 epochs
  (28.83 to 29.44) and its best checkpoint is the last one (432 min, fp32), so more epochs might help it.
- Hyperparameters are common defaults, not tuned. Training: 2x T4 on Kaggle, effective batch 32.

### Liputan6 xtreme test (n = 3,862), abstractive models

The xtreme subset keeps only test pairs whose summary has at least 90% novel 4-grams (Koto et al., 2020),
so all scores drop.

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---:|---:|---:|---:|
| IndoNanoT5-base, fine-tuned | **33.70** | **14.16** | **26.51** | **30.35** |
| IndoBART-v2, fine-tuned | 32.19 | 13.04 | 24.91 | 28.88 |

_BERTScore, novel n-grams, extractive baselines on xtreme and bootstrap CIs will be added in the evaluation phase._

## 5. Error Analysis & Qualitative Examples

<!-- TODO: hallucination, over-copying, truncated summaries. -->

## 6. Review Insights (Stage B) & Domain Shift

<!-- TODO: key findings; formal news vs informal reviews. -->

## 7. Limitations

<!-- TODO: training subset, ROUGE bias, domain shift, single-annotator human evaluation. -->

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
```

**Fine-tuning** (GPU; see `notebooks/03_finetune_indobart.ipynb` for the Kaggle setup).

```bash
python -m src.train_seq2seq configs/indobart.yaml   # also configs/indot5.yaml
```

<!-- TODO: evaluation. -->

## 9. Demo & Models

<!-- TODO: Hugging Face Spaces demo link and model links on the HF Hub. -->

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
