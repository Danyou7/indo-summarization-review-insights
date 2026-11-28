# EDA: Liputan6

Source notebook: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb).
All numbers below come from [`results/eda/summary.json`](../results/eda/summary.json)
and [`results/eda/length_stats.csv`](../results/eda/length_stats.csv).
Lengths are whitespace tokens of the author-provided tokenization.

## Data

Liputan6 (Koto et al., 2020), obtained from the authors via the official request form.
Use is limited to non-commercial research, per the authors' terms.

| Config | Train | Validation | Test |
|---|---:|---:|---:|
| canonical | 193,883 | 10,972 | 10,972 |
| xtreme | – | 4,948 | 3,862 |

Split sizes match the official dataset card exactly.

## Key findings

### 1. Short news articles, very short summaries

| Median | Train | Validation | Test |
|---|---:|---:|---:|
| Article sentences | 10 | 11 | 10 |
| Article tokens | 197 | 199 | 192 |
| Summary sentences | 2 | 2 | 2 |
| Summary tokens | 30 | 25 | 26 |
| Compression ratio (summary / article) | 0.147 | 0.122 | 0.135 |

![Length distributions](figures/eda_length_distributions.png)

Share of articles longer than common encoder limits:

| Limit | Train | Validation | Test |
|---|---:|---:|---:|
| > 256 tokens | 29.6% | 21.3% | 18.1% |
| > 512 tokens | 3.5% | 2.7% | 2.2% |
| > 1024 tokens | 0.4% | 0.4% | 0.5% |

Subword tokenizers produce more tokens than this whitespace count, so these shares are
lower bounds. The real share above 512 subwords will be checked with each model's
tokenizer in Phase 3.

### 2. Most important content sits at the start of the article

56.4% of oracle extractive sentences, i.e. the article sentences closest to the
reference, are among the first three sentences. Oracle summaries have 2.26 sentences
on average. Lead-3 should therefore be a strong baseline.

![Oracle sentence positions](figures/eda_oracle_positions.png)

### 3. Dateline prefix that summaries never contain

Most articles open with a dateline such as `Liputan6 . com , Jakarta :`.

- Standard dateline present: 85.9% of train, 99.6% of validation and 99.9% of test articles.
- Summaries that mention "Liputan6": 0.01%.
- Of the 27,380 train articles without the standard pattern, 13.6% contain a variant
  or typo (e.g. `Liputan 6 . com`, `Liputan6 , com`). The rest have no dateline at all.

**Implication:** any method that copies the first sentence, such as Lead-3, also copies
tokens the reference never has. Phase 2 will decide on one dateline-stripping step,
apply it to the input of every model alike, and report its effect on Lead-3.

### 4. Train is noisier than validation/test

| Check | Train | Validation | Test |
|---|---:|---:|---:|
| Empty article / summary | 0 / 0 | 0 / 0 | 0 / 0 |
| Duplicate IDs | 0 | 0 | 0 |
| Duplicate articles (within split) | 880 | 12 | 2 |
| Duplicate summaries (within split) | 1,112 | 14 | 5 |
| "Teaser" summaries (article opening cut off with `. . .`) | 2.67% | 0% | 0% |

- **No leakage:** zero identical articles shared between train, validation and test.
- **Teaser summaries** are not real summaries. They are the first sentences of the
  article copied verbatim, so training on them teaches a model to copy the lead.
- Train summaries are also longer (median 30 vs 25–26 tokens) and the train
  distributions are wider. We did not verify why train differs from validation/test.

**Implication (training set only, never validation/test):** drop teaser summaries and
duplicate articles before fine-tuning in Phase 3, and report how many were removed.

### 5. xtreme test vs. canonical test

The medians are almost the same: 195 vs 192 article tokens, 25 vs 26 summary tokens,
and a compression ratio of 0.128 vs 0.135. The xtreme subset is defined by more
abstractive summaries, which length statistics do not capture. Its abstractiveness
will be measured with the novel n-gram ratio in Phase 4.

## Decisions carried into later phases

1. Strip the dateline from article inputs, with the same rule for every model (Phase 2).
2. Clean the training set by removing teaser summaries and duplicate articles (Phase 3).
3. Use a max input length of 512 subword tokens and measure the truncation share per tokenizer (Phase 3).
4. Use the canonical test set for the main results and the xtreme test set as a harder secondary set.
