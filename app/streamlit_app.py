"""Demo: Indonesian summarization (Stage A) and app-review insights (Stage B).

    streamlit run app/streamlit_app.py

Tab 1 summarizes any Indonesian text with the fine-tuned models (downloaded from the Hub;
HF_TOKEN from .env or the environment if they are private). Tab 2 shows the committed
results of `python -m src.run_reviews`; it needs no model.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")  # never load TensorFlow (version conflicts on some machines)

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.error_analysis import error_flags  # noqa: E402
from src.evaluation.novel_ngrams import abstractiveness  # noqa: E402

GITHUB = "https://github.com/Danyou7/indo-summarization-review-insights"
MODEL_NOTES = {
    "IndoBART": "More faithful: highest human factuality of the two models (4.66 / 5), but copies more.",
    "IndoNanoT5": "Highest ROUGE (36.6 ROUGE-Lsum), rewrites more, but makes more factual errors (4.24 / 5).",
}
EXAMPLE = (
    "Pemerintah Provinsi DKI Jakarta menutup sementara sejumlah jalan di kawasan Monas pada Minggu pagi "
    "karena ada acara lari maraton. Ribuan peserta mengikuti lomba tersebut. Polisi mengalihkan arus "
    "kendaraan ke jalan alternatif dan meminta warga menggunakan transportasi umum."
)

st.set_page_config(page_title="Indonesian summarization & review insights", layout="wide")


# max_entries=1: keep one model in memory (free hosting has about 2.7 GB RAM).
@st.cache_resource(show_spinner="Loading model (about a minute the first time)...", max_entries=1)
def get_summarizer(name: str):
    from src.reviews.summarize import Summarizer

    return Summarizer(name)


@st.cache_data
def load_app(app: str) -> dict:
    d = ROOT / "results" / "reviews" / app
    return {"stats": json.loads((d / "stats.json").read_text()),
            "topics": pd.read_csv(d / "topics.csv", index_col="topic"),
            "summaries": pd.read_csv(d / "summaries.csv"),
            "labels": yaml.safe_load((ROOT / "configs" / "topic_labels.yaml").read_text())[app]}


st.title("Indonesian text summarization & app-review insights")
st.caption(f"Portfolio project by Danu Tirta · code and full reports on [GitHub]({GITHUB})")
tab1, tab2 = st.tabs(["Summarize a text", "App review insights"])

with tab1:
    st.markdown("Models fine-tuned on Liputan6 news (50K articles). Output is lowercase. "
                "**Non-commercial use only** (Liputan6 license).")
    model = st.radio("Model", list(MODEL_NOTES), horizontal=True, help="Default: the more faithful model.")
    st.caption(MODEL_NOTES[model])
    text = st.text_area("Indonesian news text", EXAMPLE, height=220)
    if st.button("Summarize", type="primary") and text.strip():
        with st.spinner("Summarizing (about 5-20 s on CPU)..."):
            summary = get_summarizer(model)(text)
        st.subheader("Summary")
        st.write(summary)
        flags = error_flags(summary, text)
        ab = abstractiveness([summary], [text]).iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Summary words", int(ab["summary_words"]))
        c2.metric("New 3-word phrases", f"{ab['novel_3']:.0f}%" if pd.notna(ab["novel_3"]) else "-",
                  help="Share of the summary's trigrams that are not in the input (rewriting).")
        c3.metric("Copied verbatim", "yes" if flags["full_copy"] else "no")
        if flags["new_number"]:
            st.warning(f"The summary contains numbers that are not in the text: {flags['new_numbers']}. "
                       "Check them: wrong numbers were this project's most common factual error.")

with tab2:
    app = st.selectbox("App", ["tokopedia", "seabank"], format_func=lambda a: {"tokopedia": "Tokopedia (marketplace)",
                                                                                 "seabank": "SeaBank (digital bank)"}[a])
    data = load_app(app)
    s, topics, labels = data["stats"], data["topics"], data["labels"]
    share = s["sentiment_share_%"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews analysed", f"{s['reviews_clean']:,}")
    c2.metric("Negative", f"{share['negative']}%")
    c3.metric("Positive", f"{share['positive']}%")
    c4.metric("Topics", s["n_topics"])
    st.caption(f"Newest Google Play reviews, {s['date_min'][:10]} to {s['date_max'][:10]}. Sentiment: IndoBERT "
               "fine-tuned on SmSA (0.855 accuracy on 200 hand-labelled app reviews). Topic names are the "
               "author's reading of each topic's keywords.")

    t = topics.drop(index=-1).copy()
    t["topic"] = t.index.map(labels)
    t["negative reviews"] = (t["n"] * t["%negative"] / 100).round().astype(int)
    t["positive reviews"] = (t["n"] * t["%positive"] / 100).round().astype(int)
    def ranked_bars(col: str, color: str):
        import altair as alt

        top = t.nlargest(8, col).query(f"`{col}` > 0")
        return alt.Chart(top).mark_bar(color=color).encode(
            x=alt.X(f"{col}:Q", title=col.capitalize()),
            y=alt.Y("topic:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=["topic", col, "mean_stars"])

    left, right = st.columns(2)
    left.subheader("Top complaints")
    left.altair_chart(ranked_bars("negative reviews", "#c0392b"), use_container_width=True)
    right.subheader("Top praise")
    right.altair_chart(ranked_bars("positive reviews", "#27ae60"), use_container_width=True)

    st.subheader("What each group says")
    sentiment = st.radio("Sentiment", ["negative", "positive", "neutral"], horizontal=True)
    summ = data["summaries"].query("sentiment == @sentiment").sort_values("n_reviews", ascending=False)
    st.caption("Summaries by IndoBART, rated 4.56 / 5 for representing their group (IndoNanoT5: 3.95). They "
               "mostly reuse the group's most typical reviews, including typos and informal wording.")
    for _, g in summ.iterrows():
        with st.expander(f"{labels[g['topic']]} · {g['n_reviews']} reviews · {g['mean_stars']:.1f} stars"):
            st.write(g["IndoBART"])
            st.caption(f"Keywords: {topics.loc[g['topic'], 'words']}")
