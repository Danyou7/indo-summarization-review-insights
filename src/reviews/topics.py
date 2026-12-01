"""Topic modelling of cleaned reviews with BERTopic, plus c_v coherence.

Embeddings: a multilingual sentence-transformers model. Clustering: UMAP + HDBSCAN with
a fixed seed. Topic words: c-TF-IDF with Indonesian stopwords (NLTK list plus
review-specific filler words), unigrams and bigrams. HDBSCAN leaves unclear reviews in
topic -1 ("outliers"); they are reported, not forced into a topic.
"""

from __future__ import annotations

import re

import pandas as pd

# Filler words common in app reviews that say nothing about the topic.
EXTRA_STOPWORDS = ["nya", "aplikasi", "aplikasinya", "enggak", "banget", "sangat", "sekali", "aja", "saja",
                   "tokopedia", "seabank", "sea", "bank", "kak", "min", "admin", "tolong", "terima", "kasih"]


def stopwords() -> list[str]:
    import nltk

    try:
        nltk.corpus.stopwords.words("indonesian")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    # English too: short reviews mix in "the best", "is good".
    words = nltk.corpus.stopwords.words("indonesian") + nltk.corpus.stopwords.words("english")
    return sorted(set(words) | set(EXTRA_STOPWORDS))


def embed(texts: list[str], embedding_model: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(embedding_model).encode(texts, batch_size=64, show_progress_bar=False)


def fit_topics(texts: list[str], embeddings, min_topic_size: int, min_samples: int | None = None,
               selection: str = "eom", seed: int = 42, top_n_words: int = 10, nr_topics: int | None = None):
    """Fit BERTopic on precomputed embeddings; return (model, topic id per text).

    min_samples < min_topic_size makes HDBSCAN less conservative (fewer giant clusters);
    nr_topics then merges similar topics so the result stays readable.
    """
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    model = BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=min_topic_size, min_samples=min_samples, metric="euclidean",
                              cluster_selection_method=selection, prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words=stopwords(), ngram_range=(1, 2), min_df=3),
        top_n_words=top_n_words,
    )
    topics, _ = model.fit_transform(texts, embeddings)
    if nr_topics:
        model.reduce_topics(texts, nr_topics=nr_topics)
        topics = model.topics_
    return model, list(topics)


def topic_words(model, top_n: int = 10) -> dict[int, list[str]]:
    """Top words per topic (outlier topic -1 excluded)."""
    return {t: [w for w, _ in model.get_topic(t)[:top_n] if w]
            for t in model.get_topics() if t != -1}


def coherence_cv(words: dict[int, list[str]], texts: list[str]) -> pd.Series:
    """c_v coherence per topic (gensim), on the same cleaned texts. Bigrams are split."""
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel

    docs = [re.findall(r"[a-z0-9]+", t) for t in texts]
    vocab = Dictionary(docs)
    topics = [[u for w in ws for u in w.split() if u in vocab.token2id][:10] for ws in words.values()]
    cm = CoherenceModel(topics=topics, texts=docs, dictionary=vocab, coherence="c_v", processes=1)
    return pd.Series(cm.get_coherence_per_topic(), index=list(words), name="c_v")


if __name__ == "__main__":
    sw = stopwords()
    assert "yang" in sw and "aplikasi" in sw and "transfer" not in sw
    texts = ["transfer gagal saldo hilang"] * 5 + ["pengiriman barang lambat kurir"] * 5
    cv = coherence_cv({0: ["transfer", "saldo gagal"], 1: ["kurir", "pengiriman barang"]}, texts)
    assert len(cv) == 2 and cv.between(0, 1).all(), cv
    print("topics self-check passed", cv.round(3).tolist())
