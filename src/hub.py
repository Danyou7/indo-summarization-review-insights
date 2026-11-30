"""Upload a fine-tuned model to the Hugging Face Hub with a model card."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from huggingface_hub import HfApi

CARD = """---
language: id
license: other
license_name: non-commercial-research
base_model: {base}
tags: [summarization, indonesian, liputan6]
---

# {repo_name}

`{base}` fine-tuned for Indonesian news summarization on Liputan6 (Koto et al., 2020).
Part of [indo-summarization-review-insights]({github}).

## Training

- Data: {train_used:,} articles sampled (seed {seed}) from the Liputan6 canonical train
  split after removing {teaser:,} "teaser" summaries and {duplicate:,} duplicate articles.
  The dateline (`Liputan6 . com , <City> :`) is removed from inputs.
- Max input / target length: {max_source_length} / {max_target_length} tokens.
- Early stopping on ROUGE-L of a fixed {val_used:,}-article validation subset.
- Hardware: {n_gpu}x {gpu}, {train_minutes} minutes of training.

## Results (beam search, {num_beams} beams)

ROUGE F1 from `rouge-score`, stemmer off. ROUGE-Lsum is summary-level ROUGE-L.

| Test set | n | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---:|---:|---:|---:|---:|
{rows}

## Limitations and license

- The base model lowercases text, so outputs are lowercase.
- **Non-commercial research use only.** The Liputan6 authors forbid commercial use of
  the corpus and of models trained on it (Indonesian Copyright Law No. 28/2014).
{usage}"""

INDOBART_USAGE = """
## Usage

The tokenizer needs a small wrapper (`src/models/indobart_tokenizer.py` in the GitHub repo):

```python
import torch
from transformers import AutoModelForSeq2SeqLM
from src.models.indobart_tokenizer import IndoBARTTokenizer

tok = IndoBARTTokenizer.from_pretrained("{repo_id}")
model = AutoModelForSeq2SeqLM.from_pretrained("{repo_id}")
ids = tok.encode_with_specials(article, max_length=512)
out = model.generate(torch.tensor([ids]))  # generation_config already holds decoder_start_token_id
print(tok.decode(out[0], skip_special_tokens=True))
```
"""

T5_USAGE = """
## Usage

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{repo_id}")  # requires transformers<5
model = AutoModelForSeq2SeqLM.from_pretrained("{repo_id}")
out = model.generate(**tok(article, max_length=512, truncation=True, return_tensors="pt"))
print(tok.decode(out[0], skip_special_tokens=True))
```
"""


def model_card(results_dir: Path, repo_id: str, github: str) -> str:
    """README for the Hub, filled only from files saved by src/train_seq2seq.py."""
    results_dir = Path(results_dir)
    cfg = yaml.safe_load((results_dir / "config.yaml").read_text())
    report = json.loads((results_dir / "train_report.json").read_text())
    scores = json.loads((results_dir / "scores.json").read_text())
    rows = "\n".join(
        f"| {name} | {s['n']:,} | {s['rouge1']} | {s['rouge2']} | {s['rougeL']} | {s['rougeLsum']} |"
        for name, s in scores.items()
    )
    usage = INDOBART_USAGE if cfg["model_type"] == "indobart" else T5_USAGE
    return CARD.format(
        base=cfg["model_name"], repo_name=repo_id.split("/")[-1], github=github, rows=rows,
        usage=usage.format(repo_id=repo_id), **cfg, **report,
    )


def push_model(best_dir: Path, results_dir: Path, repo_id: str, token: str,
               github: str, private: bool = True, card: str | None = None) -> str:
    """Upload `best_dir` (model + tokenizer) and its model card. Private by default.

    `card` overrides the summarization model card (used for the sentiment model).
    """
    card = card or model_card(results_dir, repo_id, github)
    (Path(best_dir) / "README.md").write_text(card, encoding="utf-8")
    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(best_dir), repo_id=repo_id,
                      ignore_patterns=["training_args.bin", "checkpoint-*"])
    return f"https://huggingface.co/{repo_id}"
