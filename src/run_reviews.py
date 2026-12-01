"""Stage B pipeline: reviews -> sentiment -> topics -> summary per topic x sentiment.

    python -m src.run_reviews configs/reviews.yaml

Per app, writes to results/reviews/<app>/ (committed; no raw review text):
    topics.csv          topic words, size, c_v coherence, sentiment mix, mean stars
    summaries.csv       one row per topic x sentiment group: size + summaries by IndoNanoT5
                        and IndoBART (generated text)
    domain_shift.csv    abstractiveness of the summaries against their input, per model
    sentiment_vs_stars.csv   predicted sentiment against the star rating
and to data/processed/reviews/<app>.parquet (gitignored): every review with its cleaned
text, sentiment and topic, plus the input text of each group.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from src.evaluation.error_analysis import flag_all
from src.evaluation.novel_ngrams import abstractiveness
from src.reviews.preprocess import preprocess
from src.reviews.sentiment import predict
from src.reviews.summarize import Summarizer, order_by_centrality, pseudo_article
from src.reviews.topics import coherence_cv, embed, fit_topics, topic_words

RAW = Path("data/raw/reviews")
PROCESSED = Path("data/processed/reviews")
RESULTS = Path("results/reviews")


def build_groups(df: pd.DataFrame, emb, min_group: int) -> pd.DataFrame:
    """One row per (topic, sentiment) with >= min_group reviews; input = centrality-ordered reviews."""
    rows = []
    for (topic, sentiment), g in df[df["topic"] != -1].groupby(["topic", "sentiment"]):
        if len(g) < min_group:
            continue
        order = g.index[order_by_centrality(emb[g.index])]
        rows.append({"topic": topic, "sentiment": sentiment, "n_reviews": len(g),
                     "mean_stars": g["score"].mean(), "centroid_review": df.loc[order[0], "text"],
                     "input": pseudo_article(df.loc[order, "text"].tolist())})
    return pd.DataFrame(rows)


def run_app(app: str, cfg: dict, summarizers: dict) -> None:
    df = preprocess(pd.read_json(RAW / f"{app}.jsonl", lines=True))
    df = pd.concat([df, predict(df["text"].tolist(), cfg["sentiment_model"])], axis=1)

    emb = embed(df["text"].tolist(), cfg["embedding_model"])
    model, df["topic"] = fit_topics(df["text"].tolist(), emb, cfg["min_topic_size"][app], cfg["min_samples"],
                                    seed=cfg["seed"], top_n_words=cfg["top_n_words"], nr_topics=cfg["nr_topics"])
    words = topic_words(model, cfg["top_n_words"])
    cv = coherence_cv(words, df["text"].tolist())
    mix = pd.crosstab(df["topic"], df["sentiment"], normalize="index").mul(100).round(1).add_prefix("%")
    topics = (df.groupby("topic").agg(n=("text", "size"), mean_stars=("score", "mean"))
              .assign(share=lambda t: (100 * t["n"] / len(df)).round(1)).join(mix)
              .join(pd.Series({t: ", ".join(w) for t, w in words.items()}, name="words")).join(cv.round(3)))

    groups = build_groups(df, emb, cfg["min_group"])
    for name, summarize in summarizers.items():
        groups[name] = [summarize(t) for t in groups["input"]]

    shift = []
    for name in [*summarizers, "centroid_review"]:
        ab = abstractiveness(groups[name].tolist(), groups["input"].tolist())
        fl = flag_all(groups[name].tolist(), groups["input"].tolist())
        shift.append({"system": name, "groups": len(groups), **ab.mean().round(3).to_dict(),
                      "full_copy_%": 100 * fl["full_copy"].mean(), "new_number_%": 100 * fl["new_number"].mean()})

    out = RESULTS / app
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    topics.round(2).to_csv(out / "topics.csv")
    groups.drop(columns=["input", "centroid_review"]).round(2).to_csv(out / "summaries.csv", index=False)
    pd.DataFrame(shift).round(2).to_csv(out / "domain_shift.csv", index=False)
    pd.crosstab(df["score"], df["sentiment"]).to_csv(out / "sentiment_vs_stars.csv")
    (out / "stats.json").write_text(json.dumps({
        "reviews_raw": int(len(pd.read_json(RAW / f"{app}.jsonl", lines=True))), "reviews_clean": len(df),
        "date_min": str(df["at"].min()), "date_max": str(df["at"].max()), "n_topics": len(words),
        "outlier_share_%": round(100 * (df["topic"] == -1).mean(), 1), "mean_c_v": round(float(cv.mean()), 3),
        "sentiment_share_%": df["sentiment"].value_counts(normalize=True).mul(100).round(1).to_dict(),
    }, indent=2))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / f"{app}.parquet")
    groups.to_parquet(PROCESSED / f"{app}_groups.parquet")
    print(f"{app}: {len(df)} reviews, {len(words)} topics, {len(groups)} groups summarized -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    cfg = yaml.safe_load(p.parse_args().config.read_text())
    summarizers = {name: Summarizer(name) for name in ["IndoNanoT5", "IndoBART"]}
    for app in cfg["apps"]:
        run_app(app, cfg, summarizers)
