"""Sentiment classifier: IndoBERT fine-tuned on SmSA (IndoNLU).

    python -m src.reviews.sentiment configs/sentiment.yaml [--results-dir DIR] [--checkpoint-dir DIR] [--smoke]

SmSA (Purwarianti & Crisdayanti, 2019; IndoNLU, Apache-2.0) has 11,000 train, 1,260
validation and 500 test reviews labelled positive / neutral / negative. The best
epoch is chosen by validation macro-F1; the test set is used once, at the end.

Output:
    results/<name>/config.yaml, metrics.json (accuracy, macro-F1, per-class report,
    confusion matrix on the SmSA test set), log_history.json
    <checkpoint-dir>/<name>/best_model/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    pipeline,
    set_seed,
)

SMSA_URL = "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/{}_preprocess.tsv"
SMSA_DIR = Path("data/raw/smsa")
LABELS = ["negative", "neutral", "positive"]


def load_smsa(split: str) -> pd.DataFrame:
    """split: train | valid | test. Cached in data/raw/smsa/."""
    path = SMSA_DIR / f"{split}.tsv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(SMSA_URL.format(split), sep="\t", header=None, names=["text", "label"]).to_csv(
            path, sep="\t", index=False)
    df = pd.read_csv(path, sep="\t")
    if not set(df["label"]) <= set(LABELS):
        raise ValueError(f"unexpected labels in {split}: {set(df['label']) - set(LABELS)}")
    return df


def _dataset(df: pd.DataFrame, tok, max_length: int) -> Dataset:
    enc = tok(df["text"].tolist(), truncation=True, max_length=max_length)
    return Dataset.from_dict({**enc, "labels": [LABELS.index(l) for l in df["label"]]})


def _metrics(pred) -> dict:
    y_pred = pred.predictions.argmax(-1)
    return {"accuracy": accuracy_score(pred.label_ids, y_pred),
            "macro_f1": f1_score(pred.label_ids, y_pred, average="macro")}


def train(config_path: Path, results_dir: Path, ckpt_dir: Path, smoke: bool = False) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    if smoke:  # tiny CPU run to catch bugs before using GPU time
        cfg.update(name=cfg["name"] + "_smoke", train_limit=32, eval_limit=16, num_train_epochs=1,
                   per_device_train_batch_size=8, per_device_eval_batch_size=8, fp16=False)
    set_seed(cfg["seed"])
    out = results_dir / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    limit = lambda df, k: df.head(cfg[k]) if cfg.get(k) else df  # noqa: E731
    train_df, val_df, test_df = (limit(load_smsa("train"), "train_limit"),
                                 limit(load_smsa("valid"), "eval_limit"), limit(load_smsa("test"), "eval_limit"))
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)})
    args = TrainingArguments(
        output_dir=str(ckpt_dir / cfg["name"]), learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        num_train_epochs=cfg["num_train_epochs"], warmup_ratio=cfg["warmup_ratio"],
        weight_decay=cfg["weight_decay"], fp16=cfg["fp16"] and torch.cuda.is_available(),
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="macro_f1", save_total_limit=1, logging_steps=50,
        report_to="none", seed=cfg["seed"],
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=_dataset(train_df, tok, cfg["max_length"]),
        eval_dataset=_dataset(val_df, tok, cfg["max_length"]), processing_class=tok,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=_metrics,
        callbacks=[EarlyStoppingCallback(cfg["early_stopping_patience"])],
    )
    trainer.train()
    trainer.save_model(str(ckpt_dir / cfg["name"] / "best_model"))

    pred = trainer.predict(_dataset(test_df, tok, cfg["max_length"]))
    y_true, y_pred = pred.label_ids, pred.predictions.argmax(-1)
    metrics = {
        "test_n": len(test_df),
        "test_accuracy": round(accuracy_score(y_true, y_pred), 4),
        "test_macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "best_val_macro_f1": trainer.state.best_metric,
        "report": classification_report(y_true, y_pred, labels=range(len(LABELS)), target_names=LABELS,
                                        output_dict=True, zero_division=0),
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred":
                             confusion_matrix(y_true, y_pred, labels=range(len(LABELS))).tolist()},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    return metrics


def model_card(results_dir: Path, repo_id: str, github: str) -> str:
    """Hugging Face README, filled from the saved config and test metrics."""
    cfg = yaml.safe_load((Path(results_dir) / "config.yaml").read_text())
    m = json.loads((Path(results_dir) / "metrics.json").read_text())
    rows = "\n".join(f"| {l} | {m['report'][l]['precision']:.3f} | {m['report'][l]['recall']:.3f} | "
                     f"{m['report'][l]['f1-score']:.3f} |" for l in LABELS)
    return f"""---
language: id
license: mit
base_model: {cfg['model_name']}
tags: [text-classification, sentiment-analysis, indonesian]
---

# {repo_id.split('/')[-1]}

`{cfg['model_name']}` fine-tuned on SmSA (IndoNLU) for 3-class sentiment (negative / neutral /
positive). Part of [indo-summarization-review-insights]({github}).

SmSA test set (n = {m['test_n']}): accuracy {m['test_accuracy']:.4f}, macro-F1 {m['test_macro_f1']:.4f}.
The best epoch was chosen on the validation set.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
{rows}

```python
from transformers import pipeline
clf = pipeline("text-classification", model="{repo_id}")
clf("aplikasinya sering error saat transfer")
```
"""


def predict(texts: list[str], model_dir: str, batch_size: int = 32) -> pd.DataFrame:
    """Label and confidence for each text."""
    clf = pipeline("text-classification", model=model_dir, tokenizer=model_dir,
                   truncation=True, max_length=128, device=0 if torch.cuda.is_available() else -1)
    res = clf(texts, batch_size=batch_size)
    return pd.DataFrame({"sentiment": [r["label"] for r in res], "confidence": [r["score"] for r in res]})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    m = train(a.config, a.results_dir, a.checkpoint_dir, a.smoke)
    print(json.dumps({k: v for k, v in m.items() if k != "report"}, indent=2))
    if a.smoke:
        out = predict(["aplikasinya bagus sekali", "transfer gagal terus"],
                      str(a.checkpoint_dir / (yaml.safe_load(a.config.read_text())["name"] + "_smoke") / "best_model"))
        assert len(out) == 2 and set(out["sentiment"]) <= set(LABELS) and out["confidence"].between(0, 1).all()
        print("sentiment smoke test passed")
