# Review insights: Tokopedia and SeaBank (Stage B)

This report reads Google Play reviews of two Indonesian apps: an online marketplace
(**Tokopedia**) and a digital bank (**SeaBank**). It groups the reviews by topic and
sentiment, and summarizes each group with the news summarizer from Stage A.

Every number comes from `results/reviews/` and `results/sentiment_indobert/`, which
`python -m src.run_reviews configs/reviews.yaml` reproduces. Figures and tables are in
`notebooks/06_review_insights.ipynb`.

## In short

**Tokopedia: 4 in 5 recent reviews are complaints.** Most of them are about money:
- Promos and vouchers that fail at checkout: 18% of complaints.
- Shipping is no longer free: 7%.
- Refunds and balance withdrawals: 10.5% (two topics).

**SeaBank: 7 in 10 reviews are positive.** Users praise free, fast transfers and ease of
use. The complaints concentrate on two things:
- Logging in and verifying the account: 21% of complaints.
- The loan feature not being available to them: about 25% of complaints across two topics.

| | Tokopedia | SeaBank |
|---|---:|---:|
| Reviews downloaded (newest) | 5,000 | 5,000 |
| Kept after cleaning (≥ 4 words) | 4,095 | 1,590 |
| Period covered | 16 Aug – 29 Nov 2026 | 21 – 29 Nov 2026 |
| Negative / neutral / positive | **81.6%** / 7.8% / 10.6% | 19.6% / 9.9% / **70.4%** |
| Topics found | 19 | 19 |

**How far to trust this.** Hand checks of 200 reviews and all 57 summaries give these
results:

- The sentiment labels are right for 85.5% of reviews. Complaints and praise are reliable;
  neutral is not.
- IndoBART's copy-heavy summaries represent their group well: 4.56 out of 5.
- IndoNanoT5's rewritten ones do so less well: 3.95.

## 1. Top complaints

![Largest complaint topics](figures/reviews_top_complaints.png)

**How the topic names were made.** Each topic name is the author's reading of the topic's
keywords and summaries; the full keyword lists are in `results/reviews/<app>/topics.csv`.
Shares are out of all negative reviews of that app:

- Tokopedia: 3,342 negative reviews, 854 of them (26%) in no topic.
- SeaBank: 312 negative reviews, 82 of them (26%) in no topic.

### Tokopedia (3,342 complaints)

| # | Complaint | Negative reviews | Share of complaints | Average stars |
|---|---|---:|---:|---:|
| 1 | **Promos and vouchers that cannot be used** (two topics: promos that fail at checkout, vouchers for new users that do not apply) | 615 | 18.4% | 1.3–1.4 |
| 2 | **Sellers and products** (inactive sellers, cancelled orders, items not as described) | 333 | 10.0% | 1.5 |
| 3 | **Shipping costs: free shipping ("gratis ongkir") is gone** | 220 | 6.6% | 1.9 |
| 4 | **Refunds and withdrawing the balance** (refunded money hard to withdraw or use) | 195 + 156 | 10.5% | 1.5–1.6 |
| 5 | **Late or missing deliveries** | 151 | 4.5% | 1.6 |

Row 4 joins two related topics: refund and balance withdrawal (195), and refunds for bad
items (156).

Smaller but notable complaint topics:

- the app is slower or harder to use, and bugs appear after updates
- an annoying puzzle verification
- scams and fake sellers
- accounts hacked or deactivated
- videos or music that play automatically

**What Tokopedia users say they like** (10.6% of reviews): cheap prices, discounts and
an easy shopping experience.

### SeaBank (312 complaints)

| # | Complaint | Negative reviews | Share of complaints | Average stars |
|---|---|---:|---:|---:|
| 1 | **Cannot log in or verify the account** (ID card or face verification fails; customer service hard to reach) | 67 | 21.5% | 2.1 |
| 2 | **Loan feature not offered or not usable** (two topics) | 79 | 25.3% | 3.2–3.9 |
| 3 | **Transfers or QRIS payments not received** while the balance was already deducted | 17 | 5.4% | 1.9 |
| 4 | **Transaction limits and phone-number verification** | 17 | 5.4% | 4.0 |
| 5 | **Pending withdrawals and slow customer service** | 10 | 3.2% | 1.6 |

Loan complaints often come with 4 or 5 stars. Users like the bank and are disappointed
not to get the loan.

**What SeaBank users praise** (70.4% of reviews): free and fast transfers, low or no
admin fees, ease of use, speed and safety.

## 2. Example summaries

For each topic × sentiment group, the reviews are ordered from most to least typical and
given to the summarizer. The examples below are lightly shortened IndoNanoT5 outputs.
They are lowercase, because the model is lowercase.

- Tokopedia, promos (312 reviews): *"... mengasih promo tapi promonya enggak bisa dipakai
  padahal jelas jelas memnuhi syarat ... jangan ditawarkan di halaman voucher promo dong."*
- Tokopedia, shipping cost (220 reviews): *"... ongkir nya bukannya gratis malah mahal
  selangit ... enggak ada lagi gratis ongkos pengiriman."*
- SeaBank, login (67 reviews): *"sampai sekarang enggak bisa masuk, meminta verifikasi
  ktp sudah diverifikasi tetap saja enggak bisa ..."*
- SeaBank, transfers (17 reviews): *"... sudah dua kali transfer ke bank lain tapi tidak
  masuk di penerimanya padahal ... saldo sudah berkurang."*

These summaries read well because they mostly **reuse the most typical reviews** (see
Section 4). That has two consequences:

- They also copy the reviewers' wording, typos and occasionally rude language.
- They sometimes miss the group's main point. For example, the Tokopedia "sellers &
  products" summary names two specific stores instead of the general complaint.

The topic keywords and counts are more reliable than any single summary.

## 3. How reliable is the sentiment?

The classifier is IndoBERT (`indobenchmark/indobert-base-p1`), fine-tuned on SmSA from
IndoNLU. Its SmSA test results (n = 500):

| | Accuracy | Macro-F1 | F1 negative | F1 neutral | F1 positive |
|---|---:|---:|---:|---:|---:|
| SmSA test | 0.902 | 0.866 | 0.946 | 0.741 | 0.912 |

**Neutral is the weak class.** Recall is 0.60: of 88 neutral test reviews, 24 were
called positive and 11 negative.

**Comparison with the star ratings.** This is a rough check, not ground truth:

| | Tokopedia | SeaBank |
|---|---:|---:|
| 1–2 star reviews predicted negative | 91.3% | 84.5% |
| 4–5 star reviews predicted positive | 52.0% | 82.1% |

Tokopedia's low agreement on 4–5 stars is mostly real: many reviewers give 5 stars and
still write a complaint.

A known error: the SeaBank "admin fees" group is marked mostly negative, but many of its
reviews are compliments about having no admin fee.

**Manual check on real app reviews.** 200 random cleaned reviews (100 per app) were
labelled by hand without seeing the model's prediction. Results are in
`results/reviews/manual_eval.json`.

| | Accuracy | Macro-F1 |
|---|---:|---:|
| SmSA test (in-domain) | 0.902 | 0.866 |
| App reviews, hand-labelled (n = 200) | **0.855** | **0.761** |
| Tokopedia only (n = 100) | 0.890 | |
| SeaBank only (n = 100) | 0.820 | |

| Human label → predicted | negative | neutral | positive |
|---|---:|---:|---:|
| negative (96) | **88** | 7 | 1 |
| neutral (21) | 6 | **10** | 5 |
| positive (83) | 7 | 3 | **73** |

**What this means:**

- **The classifier transfers reasonably to app reviews**, but loses about 5 accuracy
  points and 10 macro-F1 points.
- **Negative and positive are reliable.** It catches 92% of complaints and 88% of praise.
  Complaints are rarely mistaken for praise (1 of 96).
- **Neutral remains weak:** only 10 of 21 hand-labelled neutral reviews were caught.
  Insights from the neutral groups should be read with care.

## 4. Domain shift: a news summarizer on app reviews

The summarizers were trained on Liputan6 news. App reviews differ in several ways:

- They are informal, full of slang and typos.
- They are short, and many unrelated ones are glued together.
- They have no "lead" paragraph.

The same metrics as in Stage A are computed against each model's input.

![Domain shift](figures/reviews_domain_shift.png)

| Model | Data | Novel trigrams % | Pure copies % | Summary words |
|---|---|---:|---:|---:|
| IndoNanoT5 | news (Liputan6 test) | 25.2 | 5.0 | 25.7 |
| IndoNanoT5 | reviews, Tokopedia | 26.0 | 6.4 | 28.8 |
| IndoNanoT5 | reviews, SeaBank | 28.9 | 11.5 | 31.5 |
| IndoBART | news (Liputan6 test) | 11.8 | 21.9 | 27.2 |
| IndoBART | reviews, Tokopedia | **2.4** | **64.5** | **50.3** |
| IndoBART | reviews, SeaBank | **3.8** | **53.8** | **40.4** |

**IndoBART breaks down on reviews.** Most of its summaries become pure copies of the
first reviews, nearly twice as long as on news.

**IndoNanoT5 keeps its news behaviour.** It rewrites about as much as on news (26–29%
novel trigrams), but most of what it writes still comes from the first one or two reviews
of the group.

Both models treat the group like a news article and summarize its opening. This works
only because the group's reviews are ordered with the most typical first. Neither model
merges many reviews into one statement such as "many users report X".

No summary introduced a number that is not in its input, unlike the rare number errors
on news. With so few groups (57), this does not show the problem is gone.

**Manual check: does the summary represent the group?** For all 57 groups, the rater saw
the 10 most typical reviews and the two summaries in blind order (A/B), and rated each
summary 1–5.

| | IndoBART | IndoNanoT5 |
|---|---:|---:|
| Mean score, all groups (n = 57) | **4.56** | 3.95 |
| Tokopedia | 4.42 | 3.71 |
| SeaBank | 4.73 | 4.23 |
| Groups rated 1–2 (does not represent) | 1.8% | 8.8% |

IndoBART is rated higher: +0.61 [95% CI 0.39, 0.83], paired bootstrap.

**Copying wins here.** IndoBART mostly copies the first, most typical reviews, so its
summaries stay faithful to the group. When IndoNanoT5 rewrites, it more often mixes up or
drops the point.

This matches the news results (`reports/evaluation.md`, Section 5), where IndoBART was
also more factual than IndoNanoT5. For the insight report, **the faithful, copy-heavy
summaries are the more trustworthy ones**, even though they are less abstractive.

## 5. Method details

| Step | Choice |
|---|---|
| Scraping | `google-play-scraper`, Indonesian store, newest first. 5,000 per app in batches of 200 with 2 s pauses. Only text, stars, date, app version and helpful votes are kept; names, avatars, review ids and replies are dropped. |
| Cleaning | Lowercase. Remove URLs, e-mails, phone numbers, emoji. Shorten repeated letters. Map slang with the Colloquial Indonesian Lexicon (Salsabila et al., 2018) plus a few review terms; "co" is mapped to *checkout*, not *cowok*. Drop reviews under 4 words. |
| Sentiment | IndoBERT-base-p1 fine-tuned on SmSA. Best of 4 epochs by validation macro-F1 (epoch 2). |
| Topics | BERTopic with `paraphrase-multilingual-MiniLM-L12-v2` embeddings. UMAP (seed 42) + HDBSCAN (`min_samples` 5; `min_cluster_size` 30 for Tokopedia, 10 for SeaBank), then similar topics merged to at most 20. c-TF-IDF keywords with Indonesian and English stopwords. |
| Summaries | One pseudo-article per topic × sentiment group of ≥ 10 reviews, most typical reviews first, cut at 512 tokens. Beam search with 4 beams, `no_repeat_ngram_size` 3. 31 groups for Tokopedia, 26 for SeaBank. |

**How the topic settings were chosen.** The default HDBSCAN settings were too
conservative:

- They put 92% of Tokopedia reviews into one topic.
- They put 36% of SeaBank reviews into another.

Settings were compared without labels, on four measures: number of topics, largest-topic
share, share of reviews with no topic, and c_v coherence.

| | Tokopedia | SeaBank |
|---|---:|---:|
| Mean c_v coherence | 0.600 | 0.497 |
| Reviews in no topic | 23.6% | 21.2% |
| Largest topic | 8.7% | 12.1% |

## 6. Limitations

- **The two samples are not comparable in time.** Tokopedia's 5,000 newest reviews span
  3.5 months; SeaBank's span 8 days. SeaBank has few complaints (312) and many very short
  "bagus" reviews, which the cleaning step removes.
- **Topic names are interpretation.** They come from keywords and summaries, not from
  labelled data. About a quarter of complaints fall in no topic.
- **The sentiment model was trained on another domain.** SmSA reviews are mostly about
  restaurants and places. On 200 hand-labelled app reviews it reaches 0.855 accuracy and
  0.761 macro-F1, against 0.902 and 0.866 on SmSA. Neutral is the weak class.
- **The summaries are extractive in practice.** They show the most typical reviews, not a
  synthesis of the whole group. No reference summaries exist; the manual check covers one
  rater and 57 groups.
- **Google Play reviews are not a representative sample of users.** Unhappy users are
  more likely to write.
