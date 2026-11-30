"""Download recent Google Play reviews, without personal data.

    python -m src.reviews.scraper configs/reviews.yaml

Respects the Play Store by fetching in small batches with a pause between requests and
stopping at the configured count. Only the review text, star rating, date, app version
and helpful-vote count are kept: user names, profile images, review ids and developer
replies are dropped before anything is written to disk.

Output: data/raw/reviews/<app_key>.jsonl (gitignored; contains user-written text).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml
from google_play_scraper import Sort, reviews

OUT_DIR = Path("data/raw/reviews")
KEEP = ["content", "score", "at", "appVersion", "thumbsUpCount"]


def anonymize(review: dict) -> dict:
    """Keep only non-personal fields; dates as ISO strings."""
    row = {k: review.get(k) for k in KEEP}
    row["at"] = row["at"].isoformat() if row["at"] else None
    return row


def scrape(app_id: str, n: int, lang: str = "id", country: str = "id",
           batch: int = 200, pause: float = 2.0) -> list[dict]:
    """Newest `n` reviews of `app_id`, anonymized."""
    rows, token = [], None
    while len(rows) < n:
        result, token = reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST,
                                count=min(batch, n - len(rows)), continuation_token=token)
        rows += [anonymize(r) for r in result]
        if not result or token is None:  # no more reviews
            break
        time.sleep(pause)
    return rows[:n]


def run(config_path: Path) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for key, app_id in cfg["apps"].items():
        rows = scrape(app_id, cfg["n_reviews"], cfg["lang"], cfg["country"], pause=cfg["pause_seconds"])
        path = OUT_DIR / f"{key}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{key}: {len(rows)} reviews, {rows[-1]['at']} .. {rows[0]['at']} -> {path}")


if __name__ == "__main__":
    import datetime as dt

    r = anonymize({"reviewId": "x", "userName": "Budi", "userImage": "http://img", "content": "mantap",
                   "score": 5, "at": dt.datetime(2026, 11, 30, 8, 0), "appVersion": "3.1",
                   "thumbsUpCount": 2, "replyContent": "terima kasih"})
    assert r == {"content": "mantap", "score": 5, "at": "2026-11-30T08:00:00", "appVersion": "3.1",
                 "thumbsUpCount": 2}, r
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path, nargs="?")
    a = p.parse_args()
    if a.config:
        run(a.config)
    else:
        print("scraper self-check passed")
