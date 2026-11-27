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
| Summarization (main) | Liputan6 (Koto et al., 2020) | TODO: access, subset size used |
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

<!-- TODO: table of all models × all metrics (ROUGE-1/2/L, BERTScore, novel n-gram ratio, compression ratio) with 95% bootstrap CIs. -->

_No results yet._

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

<!-- TODO: steps per phase (data, baselines, fine-tuning on Kaggle/Colab, evaluation). -->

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
