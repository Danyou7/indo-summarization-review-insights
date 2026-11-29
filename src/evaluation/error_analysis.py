"""Automatic error flags for generated summaries, used to find examples for manual review.

Flags (per example):
- full_copy:      every trigram of the summary appears in the article (pure extraction).
- new_number:     the summary contains a number that is not in the article. A strong
                  sign of a factual error (hallucinated date, amount, count).
- new_words:      content words (not in a small stopword list) absent from the article.
                  Candidates for hallucination; many are harmless paraphrases.
- truncated:      the summary does not end with sentence-final punctuation.
- repeated_words: some word occurs 3+ times (repetition loops).
These are heuristics to find candidates; only the human evaluation measures factuality.
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd
from rouge_score import tokenize

# Frequent Indonesian function words that a paraphrase may add without new content.
STOPWORDS = set(
    "yang di ke dari dan atau dengan untuk pada dalam ini itu tersebut akan telah sudah "
    "adalah ialah juga tidak bukan belum masih karena oleh sebagai bagi agar supaya namun "
    "tetapi tapi serta saat ketika setelah sebelum hingga sampai antara para kepada terhadap "
    "bahwa jika kalau maka pun lagi lebih sangat secara mereka ia dia kami kita sejumlah "
    "kembali menjadi ada bisa dapat harus perlu mulai hanya baru akibat soal atas".split()
)
_NUMBER = re.compile(r"^\d+$")


def _tokens(text: str) -> list[str]:
    return tokenize.tokenize(text, None)


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def error_flags(summary: str, article: str) -> dict:
    s, a = _tokens(summary), _tokens(article)
    a_set = set(a)
    new = [t for t in s if t not in a_set]
    new_numbers = sorted({t for t in new if _NUMBER.match(t)})
    new_words = sorted({t for t in new if not _NUMBER.match(t) and t not in STOPWORDS})
    counts = Counter(t for t in s if t not in STOPWORDS)
    return {
        "full_copy": bool(s) and _ngrams(s, 3) <= _ngrams(a, 3),
        "new_number": bool(new_numbers),
        "new_numbers": " ".join(new_numbers),
        "new_words": " ".join(new_words),
        "n_new_words": len(new_words),
        "truncated": not summary.strip().endswith((".", "!", "?", '"')),
        "repeated_words": any(c >= 3 for c in counts.values()),
    }


def flag_all(summaries: list[str], articles: list[str]) -> pd.DataFrame:
    if len(summaries) != len(articles):
        raise ValueError(f"{len(summaries)} summaries vs {len(articles)} articles")
    return pd.DataFrame([error_flags(s, a) for s, a in zip(summaries, articles)])


if __name__ == "__main__":
    art = "Polisi menangkap 3 pencuri di Pasar Senen , Jakarta , Senin ( 5/8 ) ."
    f = error_flags("polisi menangkap 3 pencuri di pasar senen.", art)
    assert f["full_copy"] and not f["new_number"] and not f["truncated"]
    f = error_flags("polisi menangkap 7 perampok di pasar senen.", art)
    assert not f["full_copy"] and f["new_number"] and f["new_numbers"] == "7"
    assert f["new_words"] == "perampok"
    assert error_flags("polisi menangkap pencuri di", art)["truncated"]
    assert error_flags("pencuri pencuri pencuri ditangkap.", art)["repeated_words"]
    assert error_flags("polisi akan menangkap pencuri.", art)["new_words"] == ""  # 'akan' is a stopword
    print("error_analysis self-check passed")
