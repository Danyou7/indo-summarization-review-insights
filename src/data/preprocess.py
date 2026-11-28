"""Text preprocessing shared by every summarization model."""

from __future__ import annotations

import re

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
    print("preprocess self-check passed")
