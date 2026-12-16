"""
LIVE WEB DEMO — the thing to put on screen during the review.

    pip install streamlit
    streamlit run scripts/demo_app.py

Opens at http://localhost:8501. Type a Tamil-English sentence and it shows the
raw text, the normalized text, which spellings were collapsed, the extracted
intensity features and a sentiment prediction — side by side.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tannorm import TanNorm, load_dataset, split_dataset  # noqa: E402

st.set_page_config(page_title="TanNorm — Tamil-English Code-Mixed Sentiment",
                   page_icon="🎬", layout="wide")


@st.cache_resource
def load_pipeline(path):
    from scipy.sparse import hstack, csr_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import StandardScaler

    df = load_dataset(path)
    train, val, test = split_dataset(df)
    tn = TanNorm().fit(train["text"].tolist())

    outs = tn.transform_many(train["text"])
    vec = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    X = vec.fit_transform([o.normalized_with_intensity for o in outs])
    scaler = StandardScaler()
    W = csr_matrix(scaler.fit_transform(
        np.array([o.intensity.as_vector() for o in outs], dtype=float)) * 3.0)
    clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)
    clf.fit(hstack([X, W]).tocsr(), train["label"])

    def predict(out):
        Xq = vec.transform([out.normalized_with_intensity])
        Wq = csr_matrix(scaler.transform(
            np.array([out.intensity.as_vector()], dtype=float)) * 3.0)
        proba = clf.predict_proba(hstack([Xq, Wq]).tocsr())[0]
        return dict(zip(clf.classes_, proba))

    return tn, predict, df


st.title("TanNorm")
st.caption("Normalization framework for Tamil-English code-mixed sentiment analysis — "
           "Natural Language Processing (ISWE310L)")

tn, predict, df = load_pipeline(str(ROOT / "data" / "sample_tamil_english.csv"))

with st.sidebar:
    st.header("Pipeline status")
    s = tn.stats()
    st.metric("Variant spellings mapped", s["dictionary_size"])
    st.metric("Clusters discovered", s["clusters"])
    st.metric("Largest cluster", s["largest_cluster"])
    st.metric("Corpus size", len(df))
    st.divider()
    st.subheader("Class distribution")
    st.bar_chart(df["label"].value_counts())

EXAMPLES = [
    "Inniku semmaaaa happy ah iruken!!! 😍",
    "patam romba mokka, time waaste 😡",
    "kathai nalla irukku but direction mokkaa",
    "vaazhthukal team, paadam sooper 🔥🔥",
    "TICKET IRUKKUAH??",
]

choice = st.selectbox("Pick an example, or type your own below", ["(type my own)"] + EXAMPLES)
default = "" if choice == "(type my own)" else choice
text = st.text_area("Tamil-English code-mixed input", value=default, height=90,
                    placeholder="e.g. semmaaa padam da, bgm super 🔥")

if text.strip():
    out = tn.transform(text)
    f = out.intensity

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Raw input")
        st.code(out.raw, language=None)
    with c2:
        st.subheader("After TanNorm")
        st.code(out.normalized, language=None)
        st.caption(f"Normalized text with intensity token: `{out.normalized_with_intensity}`")

    st.divider()
    c3, c4 = st.columns([1, 1])

    with c3:
        st.subheader("Spelling variants collapsed")
        if out.tokens_changed:
            st.dataframe(pd.DataFrame(out.tokens_changed,
                                      columns=["Original", "Canonical"]),
                         hide_index=True, use_container_width=True)
        else:
            st.info("No variant from the mined dictionary appeared in this sentence.")

    with c4:
        st.subheader("Intensity signal preserved")
        st.metric("Intensity score", f"{f.intensity_score:.3f}", f.as_token())
        st.dataframe(pd.DataFrame({
            "Feature": ["elongation count", "longest repeat run", "repeated punctuation",
                        "caps ratio", "exclamations", "positive emoji",
                        "negative emoji", "intensifier hits"],
            "Value": [f.elongation_count, f.elongation_max_run, f.repeat_punct_count,
                      round(f.caps_ratio, 2), f.exclam_count, f.emoji_pos,
                      f.emoji_neg, f.intensifier_hits],
        }), hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("Sentiment prediction")
    proba = predict(out)
    top = max(proba, key=proba.get)
    st.success(f"**{top}**  —  confidence {proba[top]:.2f}")
    st.bar_chart(pd.Series(proba))

st.divider()
with st.expander("Ablation results (from scripts/02_run_ablation.py)"):
    p = ROOT / "results" / "ablation_results.csv"
    if p.exists():
        st.dataframe(pd.read_csv(p), hide_index=True, use_container_width=True)
        img = ROOT / "results" / "ablation_chart.png"
        if img.exists():
            st.image(str(img))
    else:
        st.warning("Run `python scripts/02_run_ablation.py` first.")
