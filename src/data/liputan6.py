"""Load the Liputan6 summarization dataset (Koto et al., 2020).

The official archive holds one JSON file per article (~225K files). Instead of
extracting it, we stream the .tar.gz once and write one JSONL file per split.

Each output record:
    id, url,
    article: list[str]   one string per sentence (original tokens joined by spaces)
    summary: list[str]   same format
    extractive_summary: list[int]   indices of oracle sentences in `article`
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import pandas as pd

RAW_ARCHIVE = Path("data/raw/liputan6_data.tar.gz")
PROCESSED_DIR = Path("data/processed/liputan6")
SPLIT_NAMES = {"train": "train", "dev": "validation", "test": "test"}
# Official sizes from the dataset card / paper.
EXPECTED_SIZES = {
    "canonical": {"train": 193_883, "validation": 10_972, "test": 10_972},
    "xtreme": {"validation": 4_948, "test": 3_862},
}


def _to_record(raw: dict) -> dict:
    return {
        "id": raw["id"],
        "url": raw["url"],
        "article": [" ".join(tokens) for tokens in raw["clean_article"]],
        "summary": [" ".join(tokens) for tokens in raw["clean_summary"]],
        "extractive_summary": raw["extractive_summary"],
    }


def convert_archive(
    archive: Path = RAW_ARCHIVE,
    out_dir: Path = PROCESSED_DIR,
    config: str = "canonical",
) -> dict[str, int]:
    """Stream the archive and write `<out_dir>/<config>/<split>.jsonl`, sorted by id.

    Returns the number of records written per split.
    """
    records: dict[str, list[dict]] = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = member.name.split("/")  # liputan6_data/<config>/<split>/<id>.json
            if not member.isfile() or len(parts) != 4 or parts[1] != config:
                continue
            split = SPLIT_NAMES[parts[2]]
            raw = json.load(tar.extractfile(member))
            records.setdefault(split, []).append(_to_record(raw))

    target = Path(out_dir) / config
    target.mkdir(parents=True, exist_ok=True)
    for split, rows in records.items():
        rows.sort(key=lambda r: r["id"])
        with open(target / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {split: len(rows) for split, rows in records.items()}


def load_liputan6(
    split: str, config: str = "canonical", processed_dir: Path = PROCESSED_DIR
) -> pd.DataFrame:
    """Load one converted split ("train", "validation" or "test") as a DataFrame."""
    path = Path(processed_dir) / config / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.data.liputan6")
    return pd.read_json(path, lines=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Liputan6 archive to JSONL.")
    parser.add_argument("--archive", type=Path, default=RAW_ARCHIVE)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--config", choices=list(EXPECTED_SIZES), default="canonical")
    args = parser.parse_args()

    counts = convert_archive(args.archive, args.out_dir, args.config)
    print(counts)
    assert counts == EXPECTED_SIZES[args.config], (
        f"Split sizes differ from the official ones: {EXPECTED_SIZES[args.config]}"
    )
    print("Split sizes match the official dataset card.")
