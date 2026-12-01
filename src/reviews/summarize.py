"""Summarize a group of reviews with the news summarizers from Stage A.

A group (one topic x one sentiment) becomes one pseudo-article: its reviews ordered by
how close they are to the group's centre in embedding space, most typical first, so the
512-token input limit keeps the most representative reviews. The models were trained on
news, so this is a domain-shift test, not their training task.

Extractive baseline: the single most central review ("centroid review").
Models are loaded from the (private) Hub repos; HF_TOKEN is read from .env.
"""

from __future__ import annotations

import numpy as np
import torch

MODELS = {
    "IndoNanoT5": ("Danyou7/indonanot5-base-liputan6", "t5"),
    "IndoBART": ("Danyou7/indobart-v2-liputan6", "indobart"),
}


def order_by_centrality(embeddings: np.ndarray) -> np.ndarray:
    """Indices sorted by cosine similarity to the mean embedding, highest first."""
    e = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    centre = e.mean(axis=0)
    return np.argsort(-(e @ centre), kind="stable")


def pseudo_article(reviews: list[str]) -> str:
    """Join reviews into one text; every review ends with sentence punctuation."""
    return " ".join(r if r.endswith((".", "!", "?")) else r + "." for r in reviews)


class Summarizer:
    def __init__(self, name: str, num_beams: int = 4, max_length: int = 82):
        from dotenv import load_dotenv
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        load_dotenv()  # HF_TOKEN for the private model repos
        repo, self.kind = MODELS[name]
        if self.kind == "indobart":
            from src.models.indobart_tokenizer import IndoBARTTokenizer

            self.tok = IndoBARTTokenizer.from_pretrained(repo)
        else:
            self.tok = AutoTokenizer.from_pretrained(repo)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(repo).eval()
        self.gen = dict(num_beams=num_beams, max_length=max_length, no_repeat_ngram_size=3, early_stopping=True)

    @torch.no_grad()
    def __call__(self, text: str) -> str:
        if self.kind == "indobart":
            ids = torch.tensor([self.tok.encode_with_specials(text, max_length=512)])
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **self.gen)
        else:
            out = self.model.generate(**self.tok(text, max_length=512, truncation=True, return_tensors="pt"), **self.gen)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()


if __name__ == "__main__":
    emb = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    assert order_by_centrality(emb).tolist() == [1, 0, 2]  # [0.9, 0.1] is closest to the mean direction
    assert pseudo_article(["transfer gagal", "saldo hilang!"]) == "transfer gagal. saldo hilang!"
    print("summarize self-check passed")
