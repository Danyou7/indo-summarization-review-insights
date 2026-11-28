"""Fine-tune IndoBART or IndoT5 on Liputan6 from a YAML config.

    python -m src.train_seq2seq configs/indobart.yaml \
        [--data-dir DIR] [--results-dir DIR] [--checkpoint-dir DIR] [--smoke] \
        [--override KEY=VALUE ...]

Steps: clean + subsample train, early stopping on ROUGE-L of a fixed validation
subset (greedy decoding), then beam search on the full test set(s).

Output, per experiment `name`:
    results/<name>/config.yaml, train_report.json, log_history.json, scores.json
    results/<name>/<test_set>/predictions.jsonl, scores_per_example.csv
    <checkpoint-dir>/<name>/best_model/      (model + tokenizer, for the HF Hub)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from src.data.liputan6 import PROCESSED_DIR, load_liputan6
from src.data.preprocess import clean_train, strip_dateline
from src.evaluation.rouge import rouge_scores

_SENT_END = re.compile(r"(?<=[.!?])\s+")


def to_lines(text: str) -> str:
    """One sentence per line, for summary-level ROUGE-L (rougeLsum)."""
    return "\n".join(s for s in _SENT_END.split(text.strip()) if s)


def load_tokenizer(cfg: dict):
    if cfg["model_type"] == "indobart":
        from src.models.indobart_tokenizer import IndoBARTTokenizer

        return IndoBARTTokenizer.from_pretrained(cfg["model_name"])
    return AutoTokenizer.from_pretrained(cfg["model_name"])


def to_dataset(df, cfg: dict, tok) -> Dataset:
    """Tokenize articles (dateline removed) and reference summaries."""
    articles = [
        " ".join(strip_dateline(a) if cfg["strip_dateline"] else a) for a in df["article"]
    ]
    summaries = [" ".join(s) for s in df["summary"]]
    src_len, tgt_len = cfg["max_source_length"], cfg["max_target_length"]
    if cfg["model_type"] == "indobart":
        input_ids = [tok.encode_with_specials(a, src_len) for a in articles]
        labels = [tok.encode_with_specials(s, tgt_len) for s in summaries]
        attention = [[1] * len(x) for x in input_ids]
    else:
        enc = tok(articles, max_length=src_len, truncation=True)
        input_ids, attention = enc["input_ids"], enc["attention_mask"]
        labels = tok(text_target=summaries, max_length=tgt_len, truncation=True)["input_ids"]
    return Dataset.from_dict(
        {"input_ids": input_ids, "attention_mask": attention, "labels": labels}
    )


def _decode(tok, ids: np.ndarray) -> list[str]:
    ids = np.where(ids != -100, ids, tok.pad_token_id)
    return [t.strip() for t in tok.batch_decode(ids, skip_special_tokens=True)]


def run(config_path: Path, data_dir: Path, results_dir: Path, ckpt_dir: Path, smoke: bool,
        overrides: list[str] | None = None):
    cfg = yaml.safe_load(Path(config_path).read_text())
    if smoke:  # tiny end-to-end run to catch bugs before using GPU hours
        cfg.update(name=cfg["name"] + "_smoke", train_subset=16, val_subset=8, test_limit=8,
                   max_steps=2, per_device_train_batch_size=2, per_device_eval_batch_size=4,
                   effective_batch_size=2, fp16=False, num_beams=2)
    for item in overrides or []:  # e.g. "max_steps=100"; values parsed as YAML; applied last
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    set_seed(cfg["seed"])  # random, numpy, torch
    out = results_dir / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    # --- data: train cleaned + subsampled; fixed validation subset for early stopping
    train_df, report = clean_train(load_liputan6("train", processed_dir=data_dir))
    train_df = train_df.sample(n=min(cfg["train_subset"], len(train_df)), random_state=cfg["seed"])
    val_df = load_liputan6("validation", processed_dir=data_dir).sample(
        n=cfg["val_subset"], random_state=cfg["seed"]
    )
    report.update(train_used=len(train_df), val_used=len(val_df))

    tok = load_tokenizer(cfg)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name"])
    gen = model.generation_config
    if cfg["model_type"] == "indobart":
        gen.decoder_start_token_id = tok.lang_id  # IndoNLG decoder starts with [indonesian]
    gen.update(num_beams=cfg["num_beams"], no_repeat_ngram_size=cfg["no_repeat_ngram_size"],
               max_length=cfg["max_target_length"] + 2, early_stopping=True)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        p, r = _decode(tok, preds), _decode(tok, labels)
        scores = rouge_scores([to_lines(x) for x in p], [to_lines(x) for x in r]).mean()
        return {**scores.round(2).to_dict(), "gen_words": float(np.mean([len(x.split()) for x in p]))}

    # Same effective batch on 1 GPU (Colab), 2 GPUs (Kaggle T4 x2, DataParallel) or CPU.
    n_gpu = max(1, torch.cuda.device_count())
    per_step = cfg["per_device_train_batch_size"] * n_gpu
    if cfg["effective_batch_size"] % per_step:
        raise ValueError(f"effective_batch_size must be a multiple of {per_step}")
    grad_accum = cfg["effective_batch_size"] // per_step
    report.update(n_gpu=n_gpu, gradient_accumulation_steps=grad_accum)

    steps = cfg.get("max_steps", -1)
    strategy = {"eval_strategy": "steps", "save_strategy": "steps", "eval_steps": steps,
                "save_steps": steps} if steps > 0 else {"eval_strategy": "epoch", "save_strategy": "epoch"}
    args = Seq2SeqTrainingArguments(
        output_dir=str(ckpt_dir / cfg["name"]),
        learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=steps,
        warmup_ratio=cfg["warmup_ratio"],
        weight_decay=cfg["weight_decay"],
        fp16=cfg["fp16"] and torch.cuda.is_available(),
        predict_with_generate=True,
        generation_max_length=cfg["max_target_length"] + 2,
        generation_num_beams=cfg["eval_num_beams"],
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
        seed=cfg["seed"],
        **strategy,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=to_dataset(train_df, cfg, tok),
        eval_dataset=to_dataset(val_df, cfg, tok),
        processing_class=tok,
        data_collator=DataCollatorForSeq2Seq(
            tok, model=model, pad_to_multiple_of=8 if args.fp16 else None
        ),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(cfg["early_stopping_patience"])],
    )
    t0 = time.time()
    trainer.train()
    report["train_minutes"] = round((time.time() - t0) / 60, 1)
    report["best_checkpoint"] = trainer.state.best_model_checkpoint
    report["best_val_rougeL"] = trainer.state.best_metric
    report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    best_dir = ckpt_dir / cfg["name"] / "best_model"
    trainer.save_model(str(best_dir))  # also saves the tokenizer

    # --- final evaluation: beam search on the full test set(s)
    scores = {}
    for test_set in cfg["test_sets"]:
        df = load_liputan6("test", config=test_set, processed_dir=data_dir)
        df = df.head(cfg.get("test_limit", len(df)))
        t0 = time.time()
        pred = trainer.predict(to_dataset(df, cfg, tok), num_beams=cfg["num_beams"])
        texts = _decode(tok, pred.predictions)
        refs = ["\n".join(s) for s in df["summary"]]
        per_ex = rouge_scores([to_lines(t) for t in texts], refs)
        per_ex.insert(0, "id", df["id"].to_numpy())
        split_dir = out / f"{test_set}_test"
        split_dir.mkdir(exist_ok=True)
        with open(split_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
            for id_, t in zip(df["id"], texts):
                f.write(json.dumps({"id": int(id_), "prediction": t}, ensure_ascii=False) + "\n")
        per_ex.to_csv(split_dir / "scores_per_example.csv", index=False)
        scores[f"{test_set}_test"] = {
            "n": len(df), **per_ex.drop(columns="id").mean().round(2).to_dict(),
            "predict_minutes": round((time.time() - t0) / 60, 1),
        }

    (out / "scores.json").write_text(json.dumps(scores, indent=2))
    (out / "train_report.json").write_text(json.dumps(report, indent=2))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--smoke", action="store_true", help="2-step run on a few examples")
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. name=pilot max_steps=100")
    a = parser.parse_args()
    scores = run(a.config, a.data_dir, a.results_dir, a.checkpoint_dir, a.smoke, a.override)
    print(json.dumps(scores, indent=2))
