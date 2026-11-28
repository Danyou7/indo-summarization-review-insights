"""Text preprocessing shared by every summarization model."""

from __future__ import annotations

import re

import pandas as pd

# "Liputan6 . com , Jakarta :" plus typos seen in train ("Liputan 6", "Liptuan6",
# "Liputan6 , com"). Requires a colon within the prefix so normal sentences stay.
_DATELINE = re.compile(
    r"^\W*li(?:pu|pt|tp)\w{0,4}\s*6?\s*[.,]?\s*(?:com\b)?\s*[,.]?\s*[^:]{0,40}?\s*:\s*",
    re.IGNORECASE,
)
# A first "sentence" that is only the brand, e.g. "Liputan6 . com ." (split artefact).
_BRAND_ONLY = re.compile(r"^\W*li(?:pu|pt|tp)\w{0,4}\s*6?\s*[.,]?\s*(?:com)?\W*$", re.I)


def strip_dateline(sentences: list[str]) -> list[str]:
    """Remove the Liputan6 dateline from the first sentence of an article.

    The rule was designed on train/validation only (see notebooks/02_baselines).
    """
    if not sentences:
        return sentences
    first = _DATELINE.sub("", sentences[0], count=1).strip()
    rest = list(sentences[1:])
    if not first or _BRAND_ONLY.match(first):
        return rest
    return [first, *rest]


def is_teaser(article: list[str], summary: list[str]) -> bool:
    """True if the 'summary' is the article opening cut off with '. . .' (see reports/eda.md)."""
    summ, art = " ".join(summary), " ".join(article)
    return summ.endswith(". . .") and art.startswith(summ[:60])


def clean_train(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop teaser summaries and duplicate articles. Use on the TRAIN split only."""
    teaser = df.apply(lambda r: is_teaser(r["article"], r["summary"]), axis=1)
    key = df["article"].map(lambda a: " ".join(a).lower())
    dup = key.duplicated() & ~teaser  # count each row under one reason only
    report = {"n_in": len(df), "teaser": int(teaser.sum()), "duplicate": int(dup.sum())}
    out = df[~teaser & ~key.duplicated()].reset_index(drop=True)
    report["n_out"] = len(out)
    return out, report


if __name__ == "__main__":
    assert strip_dateline(["Liputan6 . com , Jakarta : Polisi menangkap X .", "B ."]) == [
        "Polisi menangkap X .",
        "B .",
    ]
    assert strip_dateline(["Liptuan6 . com , Banda Aceh : A ."]) == ["A ."]
    assert strip_dateline(["Liputan 6 . com , Bogor : A ."]) == ["A ."]
    assert strip_dateline(["Liputan6 . com .", "A ."]) == ["A ."]
    # Must not touch ordinary sentences, even with an early colon.
    lautan = ["Lautan manusia : ribuan warga datang .", "B ."]
    assert strip_dateline(lautan) == lautan
    assert strip_dateline(["Menurut dia : ini benar ."]) == ["Menurut dia : ini benar ."]
    assert strip_dateline([]) == []

    art = ["Polisi menangkap pencuri motor di Jakarta Selatan pada Senin malam .", "B ."]
    toy = pd.DataFrame(
        {
            "article": [art, art, ["C ."], art],
            "summary": [["Ringkasan ."], ["Lain ."], ["C ."], [art[0][:70] + " . . ."]],
        }
    )
    assert is_teaser(toy.loc[3, "article"], toy.loc[3, "summary"])
    clean, rep = clean_train(toy)
    assert rep == {"n_in": 4, "teaser": 1, "duplicate": 1, "n_out": 2}, rep
    assert clean["summary"].tolist() == [["Ringkasan ."], ["C ."]]
    print("preprocess self-check passed")
