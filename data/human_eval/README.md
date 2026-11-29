# Human evaluation

50 random articles from the Liputan6 canonical test set (seed 42). Each article has three
summaries (Lead-3, IndoBART, IndoNanoT5) in random order under the labels A/B/C, all
lowercased so casing does not give the system away.

- `sheet.csv`: the rating sheet (article + summaries). **Not in git** because it contains
  Liputan6 text, which may not be redistributed. Recreate it with
  `python -m src.evaluation.human_eval make`.
- `key.csv`: which system is behind each label. Do not open it before rating is finished.
- `ratings.csv`: scores without text, written by `python -m src.evaluation.human_eval collect`.

Rater: one person (the author), so the results show tendencies, not agreement between raters.

## Scale (1 = very poor, 5 = very good)

Rate each summary on its own. Read the article first.

| Criterion | Question | 1 | 3 | 5 |
|---|---|---|---|---|
| **factuality** | Is everything in the summary supported by the article? | wrong or invented facts (names, numbers, events) | minor inaccuracy or unsupported detail | fully supported |
| **relevance** | Does it cover the main point of the article? | misses the main point | main point partly covered, or mixed with minor details | main point clearly covered, no filler |
| **coherence** | Does it read as one connected summary? | unrelated sentences, dangling "it/this" | understandable but jumpy | logical and connected |
| **fluency** | Is each sentence grammatical, natural Indonesian? | broken or repeated phrases | small errors | natural |

Ignore lowercase and spacing around punctuation. Do not reward length. Use `notes` for
anything notable (for example, the exact wrong fact).
