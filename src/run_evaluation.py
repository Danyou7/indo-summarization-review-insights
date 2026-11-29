"""Compare all systems on both Liputan6 test sets.

    python -m src.run_evaluation

Reads the saved predictions and per-example ROUGE of every system and writes, per
test set (canonical, xtreme), to results/evaluation/:
    summary_<test>.csv           mean ROUGE + BERTScore (95% bootstrap CI), abstractiveness, length
    significance_<test>.csv      paired bootstrap tests between systems
    bertscore_<test>.csv         per-example BERTScore F1 (cache; slow to compute on CPU)
    abstractiveness_<test>.csv   per-example novel n-grams and compression (no text)
    errors_<test>.csv            rates of automatic error flags (copying, new numbers, ...)
    new_numbers_<test>.csv       ids of summaries with numbers absent from the article
The reference summaries are included as a system for the abstractiveness columns.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data.liputan6 import load_liputan6
from src.evaluation.bootstrap import bootstrap_ci, paired_bootstrap
from src.evaluation.error_analysis import flag_all
from src.evaluation.novel_ngrams import abstractiveness
from src.evaluation.rouge import ROUGE_TYPES

RESULTS = Path("results")
OUT = RESULTS / "evaluation"

# system -> results folder holding predictions.jsonl + scores_per_example.csv
SYSTEMS = {
    "canonical": {
        "Lead-3": "lead3/test",
        "TextRank": "textrank/test",
        "IndoBART": "indobart/canonical_test",
        "IndoNanoT5": "indot5/canonical_test",
        "Oracle": "oracle/test",
    },
    "xtreme": {
        "Lead-3": "lead3_xtreme/test",
        "TextRank": "textrank_xtreme/test",
        "IndoBART": "indobart/xtreme_test",
        "IndoNanoT5": "indot5/xtreme_test",
        "Oracle": "oracle_xtreme/test",
    },
}
# (system A, system B): is A better than B?
PAIRS = [
    ("IndoNanoT5", "IndoBART"),
    ("IndoNanoT5", "Lead-3"),
    ("IndoBART", "Lead-3"),
    ("Lead-3", "TextRank"),
]
TESTED_METRICS = ["rouge1", "rouge2", "rougeLsum", "bertscore"]


def load_system(folder: str, ids: pd.Series) -> tuple[list[str], pd.DataFrame]:
    """Predictions and per-example scores, aligned to the test set's id order."""
    d = RESULTS / folder
    preds = pd.read_json(d / "predictions.jsonl", lines=True).set_index("id")["prediction"]
    scores = pd.read_csv(d / "scores_per_example.csv").set_index("id")
    if set(preds.index) != set(ids) or set(scores.index) != set(ids):
        raise ValueError(f"{folder}: ids do not match the test set")
    return preds.loc[ids].tolist(), scores.loc[ids].reset_index()


def bertscores(test_set: str, ids: pd.Series, texts: dict[str, list[str]]) -> pd.DataFrame:
    """Per-example BERTScore F1 per system (lowercased), cached because it is slow on CPU."""
    path = OUT / f"bertscore_{test_set}.csv"
    cached = pd.read_csv(path) if path.exists() else pd.DataFrame({"id": ids.to_numpy()})
    if cached["id"].tolist() != ids.tolist():
        raise ValueError(f"{path}: ids do not match the test set; delete it to recompute")
    for name, summaries in texts.items():
        if name != "Reference" and name not in cached:
            from src.evaluation.bertscore import bertscore_f1  # heavy import, only when needed

            cached[name] = bertscore_f1(summaries, texts["Reference"]).round(4)
            OUT.mkdir(parents=True, exist_ok=True)
            cached.to_csv(path, index=False)  # save after each system
    return cached


def evaluate(test_set: str) -> None:
    df = load_liputan6("test", config=test_set)
    ids = df["id"]
    # Full article (dateline kept): Oracle copies original sentences, datelines included.
    articles = [" ".join(a) for a in df["article"]]

    rows, per_example, scores = [], [], {}
    texts = {"Reference": [" ".join(s) for s in df["summary"]]}
    for name, folder in SYSTEMS[test_set].items():
        texts[name], scores[name] = load_system(folder, ids)
    bs = bertscores(test_set, ids, texts)
    for name in scores:
        scores[name]["bertscore"] = bs[name].to_numpy()

    for name, summaries in texts.items():
        abst = abstractiveness(summaries, articles)
        per_example.append(abst.assign(system=name, id=ids.to_numpy()))
        row = {"system": name, "n": len(df)}
        if name in scores:
            for m in [*ROUGE_TYPES, "bertscore"]:
                row[m] = scores[name][m].mean()
            for m in ["rougeLsum", "bertscore"]:
                ci = bootstrap_ci(scores[name][m])
                row.update({f"{m}_ci_low": ci["ci_low"], f"{m}_ci_high": ci["ci_high"]})
        row.update(abst.mean().to_dict())
        rows.append(row)

    sig = []
    for a, b in PAIRS:
        for m in TESTED_METRICS:
            r = paired_bootstrap(scores[a][m], scores[b][m])
            sig.append({"system_a": a, "system_b": b, "metric": m, **r, "significant": r["ci_low"] > 0})

    # Error flags for the generated summaries (and the reference, for scale).
    err_rows, new_numbers = [], []
    for name in ["Reference", "IndoBART", "IndoNanoT5"]:
        f = flag_all(texts[name], articles)
        err_rows.append({"system": name, "n": len(f), "full_copy_%": 100 * f["full_copy"].mean(),
                         "new_number_%": 100 * f["new_number"].mean(), "truncated_%": 100 * f["truncated"].mean(),
                         "any_new_content_word_%": 100 * (f["n_new_words"] > 0).mean(),
                         "new_content_words_mean": f["n_new_words"].mean()})
        hits = f[f["new_number"]]
        new_numbers += [{"system": name, "id": ids.iloc[i], "new_numbers": hits.loc[i, "new_numbers"]} for i in hits.index]

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(err_rows).round(2).to_csv(OUT / f"errors_{test_set}.csv", index=False)
    pd.DataFrame(new_numbers, columns=["system", "id", "new_numbers"]).to_csv(
        OUT / f"new_numbers_{test_set}.csv", index=False)
    pd.DataFrame(rows).round(2).to_csv(OUT / f"summary_{test_set}.csv", index=False)
    pd.DataFrame(sig).round(3).to_csv(OUT / f"significance_{test_set}.csv", index=False)
    cols = ["system", "id", "novel_1", "novel_2", "novel_3", "summary_words", "compression"]
    pd.concat(per_example)[cols].round(4).to_csv(OUT / f"abstractiveness_{test_set}.csv", index=False)


if __name__ == "__main__":
    for t in SYSTEMS:
        evaluate(t)
        print(t, json.dumps(pd.read_csv(OUT / f"summary_{t}.csv").to_dict("records"), indent=1))
        print(pd.read_csv(OUT / f"significance_{t}.csv").to_string())
