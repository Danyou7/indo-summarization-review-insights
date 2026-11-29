"""Abstractiveness and length statistics of summaries.

- novel_n: share of the summary's n-grams (counted with repeats) that never occur in
  the article. 0 = pure copying, 100 = fully rewritten. Same definition as the
  "% novel n-grams" statistics in See et al. (2017) and Koto et al. (2020).
- compression: summary length / article length, in words.

Tokenization is the `rouge-score` tokenizer (lowercase, [a-z0-9] tokens), so it does
not matter whether text is pre-tokenized, lowercased or cased.
"""

from __future__ import annotations

import pandas as pd
from rouge_score import tokenize

NS = (1, 2, 3)


def _tokens(text: str) -> list[str]:
    return tokenize.tokenize(text, None)


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def abstractiveness(summaries: list[str], articles: list[str], ns=NS) -> pd.DataFrame:
    """Per-example novel n-gram % (n in `ns`), summary words and compression ratio."""
    if len(summaries) != len(articles):
        raise ValueError(f"{len(summaries)} summaries vs {len(articles)} articles")
    rows = []
    for summary, article in zip(summaries, articles):
        s, a = _tokens(summary), _tokens(article)
        row = {}
        for n in ns:
            grams = _ngrams(s, n)
            seen = set(_ngrams(a, n))
            # A summary shorter than n has no n-grams: undefined, not 0% novel.
            row[f"novel_{n}"] = 100 * sum(g not in seen for g in grams) / len(grams) if grams else None
        row["summary_words"] = len(s)
        row["compression"] = len(s) / len(a) if a else None
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = abstractiveness(
        ["Polisi menangkap pencuri .", "warga menangkap maling", "x"],
        ["polisi menangkap pencuri di pasar", "polisi menangkap pencuri di pasar", "a b"],
    )
    assert df.loc[0, ["novel_1", "novel_2", "novel_3"]].tolist() == [0.0, 0.0, 0.0]  # pure copy, case ignored
    assert round(df.loc[1, "novel_1"], 2) == 66.67  # "warga", "maling" are new
    assert df.loc[1, "novel_2"] == 100.0
    assert df.loc[0, "compression"] == 3 / 5 and df.loc[0, "summary_words"] == 3
    assert pd.isna(df.loc[2, "novel_2"])  # one-word summary has no bigrams
    print("novel_ngrams self-check passed")
