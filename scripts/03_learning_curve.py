"""
STEP 3 — LOW-RESOURCE SENSITIVITY ANALYSIS

The headline ablation (script 02) compares the three variants at FULL training
size. This script repeats it across a sweep of training-set sizes.

Why it matters: normalization removes sparsity caused by spelling variation.
When training data is plentiful the model can simply memorise each spelling, so
the benefit shrinks. The interesting question — and the one a reviewer will
ask — is where the crossover lies.

Run:
    python scripts/03_learning_curve.py
    python scripts/03_learning_curve.py --sizes 100 200 400 800 --seeds 5

Outputs:
    results/learning_curve.csv
    results/learning_curve.png
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tannorm import TanNorm, load_dataset, split_dataset  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("ablation", ROOT / "scripts" / "02_run_ablation.py")
ablation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ablation)

RESULTS = ROOT / "results"
PRETTY = {"V1_raw": "V1 Raw",
          "V2_tannorm": "V2 TanNorm",
          "V3_tannorm_intensity": "V3 TanNorm+Intensity"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data" / "sample_tamil_english.csv"))
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[100, 150, 250, 400, 700, 1200, 1800])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--model", choices=["svm", "logreg"], default="logreg")
    ap.add_argument("--intensity-weight", type=float, default=3.0)
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    df = load_dataset(args.input)

    print("=" * 70)
    print("STEP 3 — Low-resource sensitivity (macro-F1 vs training size)")
    print("=" * 70)
    print(f"{'train_n':>8} " + "".join(f"{PRETTY[k]:>22}" for k in PRETTY))
    print("-" * 70)

    # Report the actual training-set size, not an unattainable requested size.
    # The stratified split has the same length for every seed.
    available = len(split_dataset(df, seed=42)[0])
    if any(n <= 0 for n in args.sizes):
        ap.error("--sizes must be positive")
    sizes = sorted({min(n, available) for n in args.sizes})
    rows = []
    for n in sizes:
        per_variant = {}
        for seed in range(args.seeds):
            train, val, test = split_dataset(df, seed=42 + seed)
            sub = train.sample(min(n, len(train)), random_state=seed)
            tn = TanNorm().fit(sub["text"].tolist())
            variants = ablation.prepare_variants(sub, test, tn)
            for name, data in variants.items():
                r = ablation.run_variant(name, data, sub["label"], test["label"],
                                         args.model, seed, args.intensity_weight)
                per_variant.setdefault(name, []).append(r["f1_macro"])

        line = f"{n:>8} "
        for name in PRETTY:
            m = float(np.mean(per_variant[name]))
            s = float(np.std(per_variant[name]))
            rows.append({"train_size": n, "variant": name, "f1_macro": m, "std": s})
            line += f"{m:>16.4f}±{s:.3f}"
        print(line)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "learning_curve.csv", index=False)

    # crossover report
    piv = out.pivot(index="train_size", columns="variant", values="f1_macro")
    piv["best"] = piv[list(PRETTY)].idxmax(axis=1)
    print("\nBest variant at each training size:")
    for n, r in piv.iterrows():
        print(f"  n={n:<6} -> {PRETTY[r['best']]}")

    # ---- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"V1_raw": "#94a3b8", "V2_tannorm": "#3b82f6",
              "V3_tannorm_intensity": "#16a34a"}
    for name, label in PRETTY.items():
        sub = out[out.variant == name]
        ax.plot(sub.train_size, sub.f1_macro, marker="o", label=label,
                color=colors[name], linewidth=2)
        ax.fill_between(sub.train_size, sub.f1_macro - sub["std"],
                        sub.f1_macro + sub["std"], color=colors[name], alpha=0.12)

    ax.set_xlabel("Training examples")
    ax.set_ylabel("Macro-F1")
    ax.set_title("TanNorm benefit vs training-set size")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curve.png", dpi=160)

    print(f"\nSaved -> results/learning_curve.csv | learning_curve.png")


if __name__ == "__main__":
    main()
