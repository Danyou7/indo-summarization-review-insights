"""TextRank extractive baseline (Mihalcea & Tarau, 2004).

Sentences are nodes; edges are TF-IDF cosine similarities computed within the
article; PageRank scores rank the sentences. The top-k are returned in their
original order so the summary reads naturally.
"""

from __future__ import annotations

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def textrank(sentences: list[str], k: int = 3, damping: float = 0.85) -> list[str]:
    """Return the `k` highest-PageRank sentences in article order."""
    if len(sentences) <= k:
        return list(sentences)
    try:
        tfidf = TfidfVectorizer(lowercase=True).fit_transform(sentences)
    except ValueError:  # no word tokens at all (e.g. only punctuation)
        return list(sentences[:k])
    sim = cosine_similarity(tfidf)
    sim[range(len(sentences)), range(len(sentences))] = 0.0  # no self-loops
    scores = nx.pagerank(nx.from_numpy_array(sim), alpha=damping)
    # Ties (e.g. a graph with no edges) fall back to earlier sentences first.
    top = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))[:k]
    return [sentences[i] for i in sorted(top)]


if __name__ == "__main__":
    doc = [
        "Banjir merendam ratusan rumah di Jakarta .",
        "Warga Jakarta mengungsi karena banjir merendam rumah mereka .",
        "Cuaca cerah di Bali .",
        "Pemerintah Jakarta mengirim bantuan untuk korban banjir .",
        "Harga cabai naik .",
    ]
    out = textrank(doc, k=3)
    assert out == [doc[0], doc[1], doc[3]], out  # the three flood sentences, in order
    assert textrank(doc[:2], k=3) == doc[:2]
    assert textrank([". .", ", ,", "! !", "? ?"], k=3) == [". .", ", ,", "! !"]
    print("textrank self-check passed")
