"""
TanNorm — Dataset loading & label harmonisation.

Works with either:
  (a) data/sample_tamil_english.csv          — the seed set shipped with the repo
  (b) the real DravidianCodeMix Tamil-English files (tamil_train.tsv etc.)

DravidianCodeMix uses verbose labels; we harmonise them onto the 4 classes
declared in the project abstract: Positive / Negative / Neutral / Mixed.
Rows labelled "not-Tamil" are dropped (they are a language-ID artefact,
not a sentiment class).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_MAP = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "mixed": "Mixed",
    "mixed_feelings": "Mixed",
    "mixed feelings": "Mixed",
    "unknown_state": "Neutral",
    "unknown state": "Neutral",
    "neutral_state": "Neutral",
}
DROP_LABELS = {"not-tamil", "not_tamil", "other_language", "not-malayalam"}
CLASSES = ["Positive", "Negative", "Neutral", "Mixed"]


def _harmonise(label: str) -> str | None:
    key = str(label).strip().lower().replace("-", "_")
    if key in DROP_LABELS:
        return None
    return LABEL_MAP.get(key, LABEL_MAP.get(key.split("_")[0], None))


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV/TSV with text+label columns (column names auto-detected)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/00_make_sample_dataset.py"
        )

    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(path, sep=sep, on_bad_lines="skip", engine="python")

    cols = {c.lower().strip(): c for c in df.columns}
    text_col = next((cols[c] for c in ("text", "comment", "sentence", "tweet", "content")
                     if c in cols), df.columns[0])
    label_col = next((cols[c] for c in ("label", "category", "sentiment", "class")
                      if c in cols), df.columns[-1])

    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].map(_harmonise)
    df = df.dropna(subset=["label"])
    df = df[df["text"].str.len() > 2].drop_duplicates(subset=["text"])
    return df.reset_index(drop=True)


def split_dataset(df: pd.DataFrame, test_size=0.2, val_size=0.1, seed=42):
    """Stratified train/val/test. The SAME split is reused across all three
    ablation variants — this is what makes the comparison fair."""
    train, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train, test_size=rel_val, stratify=train["label"], random_state=seed
    )
    return (train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True))


def describe(df: pd.DataFrame) -> str:
    counts = df["label"].value_counts()
    lines = [f"Rows: {len(df)}", "Class distribution:"]
    for label in CLASSES:
        n = int(counts.get(label, 0))
        lines.append(f"  {label:9s} {n:5d}  ({n/max(len(df),1):.1%})")
    return "\n".join(lines)
