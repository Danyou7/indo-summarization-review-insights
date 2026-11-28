"""Run an extractive baseline from a YAML config and save everything to results/.

    python -m src.run_extractive configs/lead3.yaml

Output, per experiment `name`:
    results/<name>/config.yaml
    results/<name>/<split>/predictions.jsonl     id, prediction (raw output)
    results/<name>/<split>/scores_per_example.csv
    results/<name>/scores.json                   mean ROUGE per split
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import yaml

from src.data.liputan6 import load_liputan6
from src.data.preprocess import strip_dateline
from src.evaluation.rouge import rouge_scores
from src.models.lead3 import lead_k
from src.models.textrank import textrank

RESULTS_DIR = Path("results")


def _predict(row, cfg: dict) -> list[str]:
    method, k = cfg["method"], cfg.get("k", 3)
    if method == "oracle":
        # Upper bound: oracle indices refer to the original, unstripped sentences.
        return [row.article[i] for i in sorted(row.extractive_summary)]
    article = strip_dateline(row.article) if cfg["strip_dateline"] else row.article
    if method == "lead3":
        return lead_k(article, k)
    if method == "textrank":
        return textrank(article, k)
    raise ValueError(f"Unknown method: {method}")


def run(config_path: str | Path) -> dict:
    """Run one experiment config; return mean scores per split."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    random.seed(cfg.get("seed", 42))
    np.random.seed(cfg.get("seed", 42))  # methods are deterministic; set for policy

    out_dir = RESULTS_DIR / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    means = {}
    for split in cfg["splits"]:
        df = load_liputan6(split, config=cfg.get("dataset_config", "canonical"))
        # One sentence per line, needed for summary-level ROUGE-L (rougeLsum).
        preds = ["\n".join(_predict(row, cfg)) for row in df.itertuples()]
        refs = ["\n".join(s) for s in df["summary"]]
        scores = rouge_scores(preds, refs)
        scores.insert(0, "id", df["id"].to_numpy())

        split_dir = out_dir / split
        split_dir.mkdir(exist_ok=True)
        with open(split_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
            for id_, pred in zip(df["id"], preds):
                f.write(json.dumps({"id": int(id_), "prediction": pred}, ensure_ascii=False))
                f.write("\n")
        scores.to_csv(split_dir / "scores_per_example.csv", index=False)
        means[split] = {"n": len(df), **scores.drop(columns="id").mean().round(2).to_dict()}

    (out_dir / "scores.json").write_text(json.dumps(means, indent=2))
    return means


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+", type=Path)
    for path in parser.parse_args().configs:
        print(path.stem, json.dumps(run(path)))
