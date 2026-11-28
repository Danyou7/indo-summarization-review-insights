"""Exploratory statistics for sentence-split summarization datasets (e.g. Liputan6).

Lengths are counted in whitespace tokens of the pre-tokenized text, the same
unit used in the Liputan6 paper. Subword lengths are checked later per model.
"""

from __future__ import annotations

import hashlib
import re
from itertools import combinations

import pandas as pd

# Dateline every Liputan6 article starts with, e.g. "Liputan6 . com , Jakarta :".
DATELINE_RE = re.compile(r"^\W*liputan6 \. com , (.{1,60}?) : ", re.IGNORECASE)


def _n_tokens(sentences: list[str]) -> int:
    return sum(len(s.split()) for s in sentences)


def _text_hash(sentences: list[str]) -> str:
    return hashlib.md5(" ".join(sentences).lower().encode("utf-8")).hexdigest()


def example_stats(df: pd.DataFrame) -> pd.DataFrame:
    """One row per example: sentence/token counts, compression ratio, dateline."""
    first_sent = df["article"].map(lambda a: a[0] if len(a) else "")
    dateline = first_sent.str.extract(DATELINE_RE)[0]
    stats = pd.DataFrame(
        {
            "id": df["id"],
            "article_sents": df["article"].map(len),
            "article_tokens": df["article"].map(_n_tokens),
            "summary_sents": df["summary"].map(len),
            "summary_tokens": df["summary"].map(_n_tokens),
            "has_dateline": dateline.notna(),
            "dateline_city": dateline,
        }
    )
    # Ratio is NaN for empty articles instead of a division error.
    stats["compression_ratio"] = stats["summary_tokens"] / stats[
        "article_tokens"
    ].where(stats["article_tokens"] > 0)
    return stats


def oracle_positions(df: pd.DataFrame) -> pd.Series:
    """Sentence index of every oracle (extractive) summary sentence, flattened."""
    return df["extractive_summary"].explode().dropna().astype(int)


def quality_report(splits: dict[str, pd.DataFrame]) -> dict:
    """Empty fields, duplicates within each split, and article overlap across splits."""
    hashes = {name: df["article"].map(_text_hash) for name, df in splits.items()}
    report: dict = {"per_split": {}, "cross_split_article_overlap": {}}
    for name, df in splits.items():
        report["per_split"][name] = {
            "n": len(df),
            "empty_article": int((df["article"].map(_n_tokens) == 0).sum()),
            "empty_summary": int((df["summary"].map(_n_tokens) == 0).sum()),
            "duplicate_ids": int(df["id"].duplicated().sum()),
            "duplicate_articles": int(hashes[name].duplicated().sum()),
            "duplicate_summaries": int(
                df["summary"].map(_text_hash).duplicated().sum()
            ),
        }
    for a, b in combinations(splits, 2):
        overlap = set(hashes[a]) & set(hashes[b])
        report["cross_split_article_overlap"][f"{a}&{b}"] = len(overlap)
    return report


if __name__ == "__main__":
    # Tiny self-check on a hand-made frame.
    toy = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "article": [
                ["Liputan6 . com , Jakarta : A b c .", "D e ."],
                ["X y ."],
                ["Liputan6 . com , Jakarta : A b c .", "D e ."],
            ],
            "summary": [["A b ."], ["X ."], ["A b ."]],
            "extractive_summary": [[0], [0], [0, 1]],
        }
    )
    s = example_stats(toy)
    assert s["article_tokens"].tolist() == [13, 3, 13]
    assert s["has_dateline"].tolist() == [True, False, True]
    assert s.loc[0, "dateline_city"] == "Jakarta"
    assert s.loc[0, "compression_ratio"] == 3 / 13
    assert oracle_positions(toy).tolist() == [0, 0, 0, 1]
    r = quality_report({"train": toy.iloc[:2], "test": toy.iloc[2:]})
    assert r["per_split"]["train"]["duplicate_articles"] == 0
    assert r["cross_split_article_overlap"]["train&test"] == 1
    print("eda self-check passed")
