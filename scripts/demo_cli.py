"""
LIVE DEMO — type a Tamil-English sentence, watch TanNorm process it.

Needs nothing beyond the core requirements. Use this if Streamlit won't install
on the review machine.

Run:
    python scripts/demo_cli.py                 # interactive
    python scripts/demo_cli.py --predict       # also train + predict sentiment
    python scripts/demo_cli.py "semmaaa padam da"
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tannorm import TanNorm, load_dataset, split_dataset  # noqa: E402

EXAMPLES = [
    "Inniku semmaaaa happy ah iruken!!! 😍",
    "padam romba mokka, time waste 😡",
    "kathai nalla irukku but direction mokkaa",
    "TICKET IRUKKUAH??",
    "vaazhthukal team, patam sooper",
]


def show(tn, text, clf=None):
    out = tn.transform(text)
    f = out.intensity
    print("\n" + "─" * 64)
    print(f"RAW          : {out.raw}")
    print(f"NORMALIZED   : {out.normalized}")
    print(f"WITH INT TOK : {out.normalized_with_intensity}")
    print(f"INTENSITY    : score={f.intensity_score:.3f}  bucket={f.as_token()}")
    print(f"               elongation={f.elongation_count} (max run {f.elongation_max_run}) "
          f"| caps={f.caps_ratio:.2f} | '!'={f.exclam_count} "
          f"| emoji +{f.emoji_pos}/-{f.emoji_neg} | intensifiers={f.intensifier_hits}")
    if out.tokens_changed:
        print(f"SPELLING FIX : " +
              ", ".join(f"{a} → {b}" for a, b in out.tokens_changed))
    else:
        print("SPELLING FIX : (no variant in dictionary)")
    if clf is not None:
        label, conf = clf(out)
        print(f"PREDICTION   : {label}   (confidence {conf:.2f})")
    print("─" * 64)


def build_classifier(tn, train):
    """Small TF-IDF + LogisticRegression model, trained on TanNorm+intensity."""
    import numpy as np
    from scipy.sparse import hstack, csr_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import StandardScaler

    outs = tn.transform_many(train["text"])
    vec = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    X = vec.fit_transform([o.normalized_with_intensity for o in outs])
    scaler = StandardScaler()
    W = csr_matrix(scaler.fit_transform(
        np.array([o.intensity.as_vector() for o in outs], dtype=float)) * 3.0)
    X = hstack([X, W]).tocsr()

    clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)
    clf.fit(X, train["label"])

    def predict(out):
        Xq = vec.transform([out.normalized_with_intensity])
        Wq = csr_matrix(scaler.transform(
            np.array([out.intensity.as_vector()], dtype=float)) * 3.0)
        proba = clf.predict_proba(hstack([Xq, Wq]).tocsr())[0]
        i = int(proba.argmax())
        return clf.classes_[i], float(proba[i])

    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="text to analyse (omit for interactive)")
    ap.add_argument("--predict", action="store_true", help="train and show sentiment")
    ap.add_argument("--input", default=str(ROOT / "data" / "sample_tamil_english.csv"))
    args = ap.parse_args()

    df = load_dataset(args.input)
    train, val, test = split_dataset(df)
    tn = TanNorm().fit(train["text"].tolist())
    print(f"TanNorm loaded — {tn.stats()['dictionary_size']} variant spellings mapped "
          f"across {tn.stats()['clusters']} clusters")

    clf = None
    if args.predict:
        print("Training demo classifier…")
        clf = build_classifier(tn, train)
        print("Ready.")

    if args.text:
        show(tn, " ".join(args.text), clf)
        return

    print("\nBuilt-in examples:")
    for e in EXAMPLES:
        show(tn, e, clf)

    print("\nType your own (blank line or Ctrl-C to quit):")
    try:
        while True:
            line = input("\n> ").strip()
            if not line:
                break
            show(tn, line, clf)
    except (EOFError, KeyboardInterrupt):
        pass
    print("\nBye.")


if __name__ == "__main__":
    main()
