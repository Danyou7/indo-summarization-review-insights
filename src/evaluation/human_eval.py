"""Blind human evaluation of 50 canonical-test articles.

    python -m src.evaluation.human_eval make      # writes the rating sheet + key
    python -m src.evaluation.human_eval collect   # after rating: scores without text

Each article gets the Lead-3, IndoBART and IndoNanoT5 summaries in a random order under
the labels A/B/C. All summaries are lowercased (the fine-tuned models only output
lowercase), so casing does not reveal Lead-3. Lead-3 can still be recognised by its
length; this is a known limit of the blinding.

Files in data/human_eval/:
    sheet.csv     article + 3 summaries + empty score columns. Contains dataset text,
                  so it is gitignored (Liputan6 may not be redistributed).
    key.csv       item, label -> system. No text; committed.
    ratings.csv   written by `collect`: item, system, scores. No text; committed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.liputan6 import load_liputan6
from src.data.preprocess import strip_dateline

DIR = Path("data/human_eval")
N_ARTICLES = 50
SEED = 42
SYSTEMS = {
    "Lead-3": "results/lead3/test",
    "IndoBART": "results/indobart/canonical_test",
    "IndoNanoT5": "results/indot5/canonical_test",
}
CRITERIA = ["factuality", "relevance", "coherence", "fluency"]


def _predictions(folder: str) -> pd.Series:
    return pd.read_json(Path(folder) / "predictions.jsonl", lines=True).set_index("id")["prediction"]


def make() -> None:
    df = load_liputan6("test").sample(n=N_ARTICLES, random_state=SEED).reset_index(drop=True)
    preds = {name: _predictions(folder) for name, folder in SYSTEMS.items()}
    rng = np.random.default_rng(SEED)
    sheet, key = [], []
    for item, row in enumerate(df.itertuples(), start=1):
        order = rng.permutation(list(SYSTEMS))
        for label, system in zip("ABC", order):
            summary = " ".join(preds[system][row.id].split()).lower()  # newlines -> spaces
            sheet.append({"item": item, "article_id": row.id, "label": label,
                          "article": " ".join(strip_dateline(row.article)), "summary": summary,
                          **{c: "" for c in CRITERIA}, "notes": ""})
            key.append({"item": item, "article_id": row.id, "label": label, "system": system})
    DIR.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel shows Indonesian text correctly.
    pd.DataFrame(sheet).to_csv(DIR / "sheet.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(key).to_csv(DIR / "key.csv", index=False)
    print(f"wrote {DIR / 'sheet.csv'} ({len(sheet)} summaries) and {DIR / 'key.csv'}")


def collect() -> pd.DataFrame:
    """Join filled-in scores with the key; validate 1-5 integers; save without text."""
    sheet = pd.read_csv(DIR / "sheet.csv", encoding="utf-8-sig")
    key = pd.read_csv(DIR / "key.csv")
    scores = sheet[["item", "label", *CRITERIA, "notes"]].merge(key, on=["item", "label"], validate="1:1")
    for c in CRITERIA:
        bad = scores[~scores[c].isin([1, 2, 3, 4, 5])]
        if len(bad):
            raise ValueError(f"{c}: {len(bad)} missing or not 1-5, e.g. item {bad['item'].iloc[0]}")
    scores = scores[["item", "article_id", "system", *CRITERIA, "notes"]]
    scores.to_csv(DIR / "ratings.csv", index=False)

    # Paired bootstrap between systems on the same articles (results/evaluation/).
    from src.evaluation.bootstrap import paired_bootstrap

    out = Path("results/evaluation")
    out.mkdir(parents=True, exist_ok=True)
    systems = sorted(scores["system"].unique())
    sig = []
    for c in CRITERIA:
        wide = scores.pivot(index="item", columns="system", values=c)
        for i, a in enumerate(systems):
            for b in systems[i + 1:]:
                r = paired_bootstrap(wide[a], wide[b])
                sig.append({"criterion": c, "system_a": a, "system_b": b, **r,
                            "significant": r["ci_low"] > 0 or r["ci_high"] < 0})
    pd.DataFrame(sig).round(3).to_csv(out / "human_eval_significance.csv", index=False)
    summary = scores.groupby("system")[CRITERIA].agg(["mean", "std"]).round(2)
    summary[("factuality", "share_le_3_%")] = scores.groupby("system")["factuality"].apply(
        lambda s: round(100 * (s <= 3).mean(), 1))
    summary.to_csv(out / "human_eval_summary.csv")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["make", "collect"])
    a = p.parse_args()
    if a.action == "make":
        make()
    else:
        print(collect())
