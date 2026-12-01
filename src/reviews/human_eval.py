"""Manual checks for Stage B (run after `python -m src.run_reviews`).

    python -m src.reviews.human_eval make      # writes the two sheets + key
    python -m src.reviews.human_eval collect   # after labelling: metrics without text

1. Sentiment: 100 random cleaned reviews per app, labelled by hand as negative / neutral /
   positive, without seeing the model's prediction. Measures the SmSA-trained classifier
   on real app reviews (domain shift for sentiment).
2. Summaries: for every topic x sentiment group, the 10 most central reviews and two
   summaries (IndoNanoT5, IndoBART) shown in random order as A / B. Rated 1-5 on
   "does this summary represent what the reviews say?".

Sheets contain review text, so they are gitignored. key.csv and the collected scores are
committed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.reviews.sentiment import LABELS

DIR = Path("data/human_eval")
PROCESSED = Path("data/processed/reviews")
APPS = ["tokopedia", "seabank"]
N_PER_APP = 100
SEED = 42
SUMMARIZERS = ["IndoNanoT5", "IndoBART"]


def make() -> None:
    rng = np.random.default_rng(SEED)
    sent, summ, key = [], [], []
    for app in APPS:
        df = pd.read_parquet(PROCESSED / f"{app}.parquet")
        for i, (_, r) in enumerate(df.sample(n=N_PER_APP, random_state=SEED).iterrows()):
            sent.append({"item": f"{app}-{i + 1}", "app": app, "text": r["text"], "label": ""})
            key.append({"sheet": "sentiment", "item": f"{app}-{i + 1}", "label": "", "value": r["sentiment"]})
        groups = pd.read_parquet(PROCESSED / f"{app}_groups.parquet")
        for _, g in groups.iterrows():
            item = f"{app}-t{g['topic']}-{g['sentiment']}"
            reviews = re.split(r"(?<=[.!?])\s+", g["input"])[:10]  # most central first
            for label, system in zip("AB", rng.permutation(SUMMARIZERS)):
                summ.append({"item": item, "app": app, "n_reviews": g["n_reviews"],
                             "reviews": "\n".join(reviews), "label": label, "summary": g[system], "score": ""})
                key.append({"sheet": "summary", "item": item, "label": label, "value": system})
    DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sent).to_csv(DIR / "review_sentiment_sheet.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summ).to_csv(DIR / "review_summary_sheet.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(key).to_csv(DIR / "review_key.csv", index=False)
    print(f"wrote {len(sent)} reviews to label and {len(summ)} summaries to rate in {DIR}")


def collect() -> dict:
    key = pd.read_csv(DIR / "review_key.csv").fillna({"label": ""})
    sent = pd.read_csv(DIR / "review_sentiment_sheet.csv", encoding="utf-8-sig")
    sent["label"] = sent["label"].astype(str).str.strip().str.lower()
    bad = sent[~sent["label"].isin(LABELS)]
    if len(bad):
        raise ValueError(f"{len(bad)} sentiment labels missing or not in {LABELS}, e.g. {bad['item'].iloc[0]}")
    pred = key[key["sheet"] == "sentiment"].set_index("item")["value"]
    y_true, y_pred = sent["label"], pred.loc[sent["item"]].to_numpy()
    sentiment = {"n": len(sent), "accuracy": round(accuracy_score(y_true, y_pred), 4),
                 "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
                 "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred":
                                      confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
                 "per_app_accuracy": {a: round(accuracy_score(y_true[sent["app"] == a], y_pred[sent["app"] == a]), 4)
                                      for a in APPS}}
    summ = pd.read_csv(DIR / "review_summary_sheet.csv", encoding="utf-8-sig")
    if not summ["score"].isin([1, 2, 3, 4, 5]).all():
        raise ValueError("summary scores must all be 1-5")
    summ = summ.merge(key[key["sheet"] == "summary"].rename(columns={"value": "system"}), on=["item", "label"])
    summ[["item", "app", "n_reviews", "system", "score"]].to_csv(DIR / "review_summary_ratings.csv", index=False)
    pd.DataFrame([{"item": i, "label": l} for i, l in zip(sent["item"], y_true)]).to_csv(
        DIR / "review_sentiment_labels.csv", index=False)

    from src.evaluation.bootstrap import paired_bootstrap

    wide = summ.pivot(index="item", columns="system", values="score")
    result = {
        "sentiment": sentiment,
        "summaries": {
            "n_groups": len(wide),
            "mean_score": summ.groupby("system")["score"].mean().round(2).to_dict(),
            "mean_score_per_app": {f"{a}/{s}": v for (a, s), v in
                                   summ.groupby(["app", "system"])["score"].mean().round(2).items()},
            "share_score_le_2_%": summ.groupby("system")["score"].apply(lambda s: round(100 * (s <= 2).mean(), 1)).to_dict(),
            "IndoBART_minus_IndoNanoT5": {k: round(float(v), 3) for k, v in
                                          paired_bootstrap(wide["IndoBART"], wide["IndoNanoT5"]).items()},
        },
    }
    (Path("results/reviews") / "manual_eval.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["make", "collect"])
    a = p.parse_args()
    if a.action == "make":
        make()
    else:
        import json

        print(json.dumps(collect(), indent=2))
