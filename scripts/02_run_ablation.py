"""
STEP 2 — THE ABLATION STUDY  (the core experiment of the project)

Trains ONE model architecture on THREE input variants, same split, same seed:

    V1  RAW              generic cleanup only            (baseline)
    V2  TANNORM          + rules + variant dictionary    (does normalization help?)
    V3  TANNORM + INT    + intensity features            (does the preserved
                                                          emphasis signal help?)

This is a fast CPU baseline (TF-IDF + Linear classifier) so it runs in seconds
on any laptop. Script 04 provides an optional XLM-R experiment.

Run:
    python scripts/02_run_ablation.py
    python scripts/02_run_ablation.py --model logreg --seeds 5

Outputs (in results/):
    ablation_results.csv           the numbers table
    ablation_results.md            same table, ready to paste into slides
    ablation_chart.png             macro-F1 bar chart
    confusion_<variant>.png        per-variant confusion matrices
    per_class_report.txt           precision/recall/F1 per class
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tannorm import (TanNorm, load_dataset, split_dataset, describe,  # noqa: E402
                     CLASSES, extract_intensity)
from tannorm.intensity import IntensityFeatures  # noqa: E402

RESULTS = ROOT / "results"


# --------------------------------------------------------------- featurizer
def build_vectorizer():
    """Word + character n-grams. Char n-grams matter a lot for code-mixed text
    because they survive spelling variation the word-level view cannot."""
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                 min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=2, sublinear_tf=True)),
    ])


def make_model(name, seed):
    if name == "svm":
        return LinearSVC(C=0.5, class_weight="balanced", random_state=seed, max_iter=4000)
    return LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000,
                              random_state=seed, n_jobs=-1)


def intensity_matrix(texts):
    return np.array([extract_intensity(t).as_vector() for t in texts], dtype=float)


# ------------------------------------------------------------------ variants
def prepare_variants(train, test, tn: TanNorm):
    """Returns {variant_name: (X_train_text, X_test_text, extra_train, extra_test)}"""
    tr_out = tn.transform_many(train["text"])
    te_out = tn.transform_many(test["text"])

    return {
        "V1_raw": (
            train["text"].tolist(), test["text"].tolist(), None, None,
        ),
        "V2_tannorm": (
            [o.normalized for o in tr_out], [o.normalized for o in te_out], None, None,
        ),
        # V3 injects the preserved emphasis signal two ways:
        #   (a) as a discrete [INT=k] token the n-gram view can use
        #   (b) as a weighted numeric feature block appended to the matrix
        "V3_tannorm_intensity": (
            [o.normalized_with_intensity for o in tr_out],
            [o.normalized_with_intensity for o in te_out],
            np.array([o.intensity.as_vector() for o in tr_out], dtype=float),
            np.array([o.intensity.as_vector() for o in te_out], dtype=float),
        ),
    }


def run_variant(name, data, y_train, y_test, model_name, seed, intensity_weight=3.0):
    tr_text, te_text, tr_extra, te_extra = data

    vec = build_vectorizer()
    Xtr = vec.fit_transform(tr_text)
    Xte = vec.transform(te_text)

    if tr_extra is not None:
        # TF-IDF gives ~20k sparse columns; 10 raw numeric columns would be
        # drowned out, so the intensity block is standardised and up-weighted.
        scaler = StandardScaler()
        Wtr = csr_matrix(scaler.fit_transform(tr_extra) * intensity_weight)
        Wte = csr_matrix(scaler.transform(te_extra) * intensity_weight)
        Xtr = hstack([Xtr, Wtr]).tocsr()
        Xte = hstack([Xte, Wte]).tocsr()

    clf = make_model(model_name, seed)
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)

    p, r, f, _ = precision_recall_fscore_support(
        y_test, pred, average="macro", zero_division=0)
    return {
        "variant": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f,
        "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
        "n_features": Xtr.shape[1],
        "_pred": pred,
    }


# ---------------------------------------------------------------- reporting
def plot_results(df, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["V1\nRaw", "V2\nTanNorm", "V3\nTanNorm+Intensity"]
    metrics = ["accuracy", "f1_macro"]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#94a3b8", "#3b82f6"]
    for i, m in enumerate(metrics):
        vals = df[m].values
        bars = ax.bar(x + (i - 0.5) * width, vals, width,
                      label=m.replace("_", " ").title(), color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", fontsize=9)

    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("TanNorm Ablation — effect of normalization and intensity features")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_confusion(y_true, pred, name, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data" / "sample_tamil_english.csv"))
    ap.add_argument("--model", choices=["svm", "logreg"], default="logreg")
    ap.add_argument("--intensity-weight", type=float, default=3.0,
                    help="scale factor on the intensity feature block")
    ap.add_argument("--seeds", type=int, default=3,
                    help="average over N random seeds (reduces noise)")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)

    print("=" * 66)
    print("STEP 2 — TanNorm ABLATION STUDY")
    print("=" * 66)

    df = load_dataset(args.input)
    print(describe(df))

    all_runs = []
    last_preds, last_y = {}, None

    for seed in range(args.seeds):
        train, val, test = split_dataset(df, seed=42 + seed)
        # dictionary re-mined per split, always from train only
        tn = TanNorm().fit(train["text"].tolist())
        variants = prepare_variants(train, test, tn)

        for name, data in variants.items():
            res = run_variant(name, data, train["label"], test["label"],
                              args.model, seed, args.intensity_weight)
            last_preds[name] = res.pop("_pred")
            all_runs.append({**res, "seed": seed})
        last_y = test["label"]

        print(f"  seed {seed}: dictionary={tn.stats()['dictionary_size']} variants mapped")

    runs = pd.DataFrame(all_runs)
    summary = (runs.groupby("variant", sort=False)
               [["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]]
               .mean().reset_index())

    print("\n" + "=" * 66)
    print(f"RESULTS  (mean over {args.seeds} seeds, model={args.model})")
    print("=" * 66)
    print(f"{'Variant':<24}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'MacroF1':>10}")
    print("-" * 66)
    for _, r in summary.iterrows():
        print(f"{r['variant']:<24}{r['accuracy']:>8.4f}{r['precision_macro']:>8.4f}"
              f"{r['recall_macro']:>8.4f}{r['f1_macro']:>10.4f}")

    base = summary.iloc[0]["f1_macro"]
    print("-" * 66)
    for _, r in summary.iloc[1:].iterrows():
        d = r["f1_macro"] - base
        print(f"  {r['variant']:<22} macro-F1 change vs raw: {d:+.4f} "
              f"({d/base*100:+.2f}%)")

    # ---- save artefacts
    summary.to_csv(RESULTS / "ablation_results.csv", index=False)
    runs.to_csv(RESULTS / "ablation_runs_all_seeds.csv", index=False)

    md = ["# TanNorm — Ablation Results", "",
          f"Model: `{args.model}` (TF-IDF word 1-2 + char\\_wb 2-5) · "
          f"mean over {args.seeds} seeds · identical stratified split per seed", "",
          "| Variant | Accuracy | Precision (macro) | Recall (macro) | **Macro-F1** |",
          "|---|---|---|---|---|"]
    pretty = {"V1_raw": "V1 — Raw text",
              "V2_tannorm": "V2 — TanNorm normalized",
              "V3_tannorm_intensity": "V3 — TanNorm + intensity features"}
    for _, r in summary.iterrows():
        md.append(f"| {pretty[r['variant']]} | {r['accuracy']:.4f} | "
                  f"{r['precision_macro']:.4f} | {r['recall_macro']:.4f} | "
                  f"**{r['f1_macro']:.4f}** |")
    md += ["", f"Baseline macro-F1 (V1): {base:.4f}", ""]
    for _, r in summary.iloc[1:].iterrows():
        md.append(f"- {pretty[r['variant']]}: **{r['f1_macro']-base:+.4f}** macro-F1 vs raw")
    (RESULTS / "ablation_results.md").write_text("\n".join(md), encoding="utf-8")

    plot_results(summary, RESULTS / "ablation_chart.png")
    lines = []
    for name, pred in last_preds.items():
        plot_confusion(last_y, pred, name, RESULTS / f"confusion_{name}.png")
        lines.append(f"\n{'='*60}\n{name}\n{'='*60}")
        lines.append(classification_report(last_y, pred, labels=CLASSES, zero_division=0))
    (RESULTS / "per_class_report.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nSaved -> results/ablation_results.csv | .md")
    print(f"Saved -> results/ablation_chart.png")
    print(f"Saved -> results/confusion_*.png | per_class_report.txt")


if __name__ == "__main__":
    main()
