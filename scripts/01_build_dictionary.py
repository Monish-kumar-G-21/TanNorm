"""
STEP 1 — Mine the TanNorm variant dictionary from the TRAINING split only.

Run:
    python scripts/01_build_dictionary.py
    python scripts/01_build_dictionary.py --input data/tamil_train.tsv

Outputs (in data/):
    variant_dictionary.json        {variant -> canonical}
    variant_clusters.json          full cluster records
    variant_clusters_report.md     the table to SHOW IN THE REVIEW
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tannorm import TanNorm, load_dataset, split_dataset, describe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data" / "sample_tamil_english.csv"))
    ap.add_argument("--min-freq", type=int, default=1)
    ap.add_argument("--max-edit", type=int, default=2)
    args = ap.parse_args()

    print("=" * 62)
    print("STEP 1 — TanNorm Variant Dictionary Mining")
    print("=" * 62)

    df = load_dataset(args.input)
    print(f"\nLoaded: {args.input}")
    print(describe(df))

    train, val, test = split_dataset(df)
    print(f"\nSplit -> train {len(train)} | val {len(val)} | test {len(test)}")
    print("(dictionary is mined from TRAIN ONLY — no test leakage)")

    tn = TanNorm().fit(train["text"].tolist(),
                       min_freq=args.min_freq,
                       max_edit_distance=args.max_edit)
    tn.save(ROOT / "data")

    print(f"\nDictionary built: {tn.stats()}")
    print("\nTop collapsed clusters:")
    print(f"{'CANONICAL':<16} {'VARIANTS COLLAPSED'}")
    print("-" * 62)
    for c in tn.clusters[:15]:
        print(f"{c['canonical']:<16} {', '.join(c['variants'])}")

    print("\nWorked example:")
    demo = "Inniku semmaaaa happy ah iruken!!! 😍 padam romba nallaa irunthuchu"
    out = tn.transform(demo)
    print(f"  RAW        : {out.raw}")
    print(f"  NORMALIZED : {out.normalized}")
    print(f"  INTENSITY  : score={out.intensity.intensity_score} "
          f"token={out.intensity.as_token()}")
    print(f"  CHANGED    : {out.tokens_changed}")

    print(f"\nSaved -> data/variant_dictionary.json")
    print(f"Saved -> data/variant_clusters_report.md  (show this table to your reviewer)")


if __name__ == "__main__":
    main()
