"""Lead-k extractive baseline: the first k sentences of the article."""

from __future__ import annotations


def lead_k(sentences: list[str], k: int = 3) -> list[str]:
    """Return the first `k` sentences (all of them if the article is shorter)."""
    return list(sentences[:k])


if __name__ == "__main__":
    assert lead_k(["a .", "b .", "c .", "d ."]) == ["a .", "b .", "c ."]
    assert lead_k(["a ."], k=3) == ["a ."]
    print("lead3 self-check passed")
