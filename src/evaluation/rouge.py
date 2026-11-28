"""ROUGE F1 for Indonesian summaries.

Uses `rouge-score` with the stemmer OFF (its Porter stemmer is English-only).
Its default tokenizer lowercases and keeps only [a-z0-9] tokens, so the
author-provided tokenization (spaces around punctuation) does not matter.

Pass sentences joined by "\n": rougeLsum (summary-level ROUGE-L, what the
official Perl ROUGE script reports as ROUGE-L) splits on newlines; the other
metrics treat newlines as spaces.
"""

from __future__ import annotations

import pandas as pd
from rouge_score import rouge_scorer

ROUGE_TYPES = ["rouge1", "rouge2", "rougeL", "rougeLsum"]


def rouge_scores(predictions: list[str], references: list[str]) -> pd.DataFrame:
    """Per-example ROUGE-1/2/L F1, scaled to 0-100."""
    if len(predictions) != len(references):
        raise ValueError(f"{len(predictions)} predictions vs {len(references)} refs")
    scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=False)
    rows = []
    for pred, ref in zip(predictions, references):
        s = scorer.score(target=ref, prediction=pred)
        rows.append({t: 100 * s[t].fmeasure for t in ROUGE_TYPES})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = rouge_scores(["polisi menangkap pencuri", "abc"], ["Polisi menangkap pencuri .", "xyz"])
    assert df.loc[0].tolist() == [100.0] * 4
    assert df.loc[1].tolist() == [0.0] * 4
    # Summary-level LCS matches sentences regardless of their order.
    swapped = rouge_scores(["b c d\na b c"], ["a b c\nb c d"]).loc[0]
    assert swapped["rougeLsum"] == 100.0 and swapped["rougeL"] < 100.0
    # Stemmer must be off: Indonesian affixes are not stripped.
    assert rouge_scores(["menangkap"], ["tangkap"]).loc[0, "rouge1"] == 0.0
    print("rouge self-check passed")
