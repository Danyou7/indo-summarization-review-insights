"""BERTScore F1 for Indonesian summaries.

Same setup as Koto et al. (2020): `bert-base-multilingual-cased`, layer 9, no baseline
rescaling. By default both sides are lowercased, because the fine-tuned models
(IndoBART, IndoNanoT5) only produce lowercase text and a cased model would otherwise
penalise them for casing alone.
"""

from __future__ import annotations

import numpy as np

MODEL = "google-bert/bert-base-multilingual-cased"
LAYER = 9
_scorer = None


def _get_scorer():
    global _scorer
    if _scorer is None:
        from bert_score import BERTScorer

        _scorer = BERTScorer(model_type=MODEL, num_layers=LAYER, lang="id")
    return _scorer


def bertscore_f1(predictions: list[str], references: list[str], lowercase: bool = True,
                 batch_size: int = 64) -> np.ndarray:
    """Per-example BERTScore F1, scaled to 0-100."""
    if len(predictions) != len(references):
        raise ValueError(f"{len(predictions)} predictions vs {len(references)} refs")
    norm = (lambda t: " ".join(t.split()).lower()) if lowercase else (lambda t: " ".join(t.split()))
    _, _, f1 = _get_scorer().score([norm(p) for p in predictions], [norm(r) for r in references],
                                   batch_size=batch_size)
    return 100 * f1.numpy()


if __name__ == "__main__":
    f = bertscore_f1(
        ["Polisi menangkap pencuri di pasar .", "harga cabai naik tajam", "polisi menangkap pencuri di pasar"],
        ["polisi menangkap pencuri di pasar", "polisi menangkap pencuri di pasar", "polisi menangkap pencuri di pasar"],
    )
    assert f[0] > f[1] and f[2] > 99.9, f  # paraphrase-free copy ~100, unrelated text lower
    assert round(f[0], 4) == round(bertscore_f1(["polisi menangkap pencuri di pasar ."],
                                                ["Polisi menangkap pencuri di pasar"])[0], 4)  # case ignored
    print("bertscore self-check passed", f.round(2))
