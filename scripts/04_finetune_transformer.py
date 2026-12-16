"""
STEP 4 — TRANSFORMER ABLATION (XLM-R / mBERT)

Same three-variant design as script 02, but with the transformer named in the
project abstract. Needs a GPU — use Google Colab (Runtime > Change runtime type
> T4 GPU). On CPU this will take hours; on a T4 it is ~5 minutes per variant
for the seed dataset.

Install first:
    pip install torch transformers datasets scikit-learn accelerate

Run:
    python scripts/04_finetune_transformer.py
    python scripts/04_finetune_transformer.py --model bert-base-multilingual-cased
    python scripts/04_finetune_transformer.py --epochs 4 --variants V2_tannorm

How intensity enters the transformer (variant V3)
-------------------------------------------------
Transformers take text, not feature vectors, so the intensity score is
discretised into a control token prepended to the sequence:

    [INT=0] ... [INT=4]  ->  "[INT=3] kadhai semma irukku"

The tokens are added to the tokenizer vocabulary and the embedding matrix is
resized, so the model learns a dedicated embedding for each intensity bucket.

Outputs:
    results/transformer_ablation.csv
    results/transformer_ablation.md
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tannorm import TanNorm, load_dataset, split_dataset, CLASSES  # noqa: E402

RESULTS = ROOT / "results"


def build_variant_texts(split_df, tn, variant):
    outs = tn.transform_many(split_df["text"])
    if variant == "V1_raw":
        return split_df["text"].tolist()
    if variant == "V2_tannorm":
        return [o.normalized for o in outs]
    if variant == "V3_tannorm_intensity":
        return [o.normalized_with_intensity for o in outs]
    raise ValueError(variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data" / "sample_tamil_english.csv"))
    ap.add_argument("--model", default="xlm-roberta-base",
                    help="xlm-roberta-base | bert-base-multilingual-cased | ai4bharat/indic-bert")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variants", nargs="+",
                    default=["V1_raw", "V2_tannorm", "V3_tannorm_intensity"])
    args = ap.parse_args()

    try:
        import torch
        from datasets import Dataset
        from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                                  Trainer, TrainingArguments, set_seed)
    except ImportError as e:
        print("Missing dependency:", e)
        print("Install with: pip install torch transformers datasets accelerate scikit-learn")
        sys.exit(1)

    RESULTS.mkdir(exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}  |  Model: {args.model}")
    if device == "cpu":
        print("WARNING: no GPU detected. This will be very slow — use Colab with a T4.")

    df = load_dataset(args.input)
    train, val, test = split_dataset(df, seed=args.seed)
    tn = TanNorm().fit(train["text"].tolist())
    print(f"TanNorm dictionary: {tn.stats()}")

    label2id = {c: i for i, c in enumerate(CLASSES)}
    id2label = {i: c for c, i in label2id.items()}

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        p, r, f, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0)
        return {"accuracy": accuracy_score(labels, preds),
                "precision_macro": p, "recall_macro": r, "f1_macro": f,
                "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0)}

    rows = []
    for variant in args.variants:
        print("\n" + "=" * 62)
        print(f"VARIANT: {variant}")
        print("=" * 62)

        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=len(CLASSES), id2label=id2label, label2id=label2id)

        if variant == "V3_tannorm_intensity":
            new_tokens = [f"[INT={k}]" for k in range(5)]
            tok.add_tokens(new_tokens)
            model.resize_token_embeddings(len(tok))
            print(f"Added intensity control tokens: {new_tokens}")

        def make_ds(split_df):
            texts = build_variant_texts(split_df, tn, variant)
            ds = Dataset.from_dict({"text": texts,
                                    "labels": [label2id[l] for l in split_df["label"]]})
            return ds.map(lambda b: tok(b["text"], truncation=True,
                                        padding="max_length", max_length=args.max_len),
                          batched=True)

        ds_train, ds_val, ds_test = make_ds(train), make_ds(val), make_ds(test)

        targs = TrainingArguments(
            output_dir=str(ROOT / "runs" / variant),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size * 2,
            learning_rate=args.lr,
            warmup_ratio=0.1,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="no",
            logging_steps=50,
            seed=args.seed,
            report_to=[],
            fp16=(device == "cuda"),
        )

        trainer = Trainer(model=model, args=targs, train_dataset=ds_train,
                          eval_dataset=ds_val, compute_metrics=metrics)
        trainer.train()
        res = trainer.evaluate(ds_test)
        print({k: round(v, 4) for k, v in res.items() if k.startswith("eval_")})

        rows.append({"variant": variant,
                     "accuracy": res["eval_accuracy"],
                     "precision_macro": res["eval_precision_macro"],
                     "recall_macro": res["eval_recall_macro"],
                     "f1_macro": res["eval_f1_macro"],
                     "f1_weighted": res["eval_f1_weighted"]})

        del model, trainer
        if device == "cuda":
            torch.cuda.empty_cache()

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "transformer_ablation.csv", index=False)

    md = [f"# Transformer Ablation — `{args.model}`", "",
          f"Epochs: {args.epochs} · LR: {args.lr} · batch: {args.batch_size} · "
          f"seed: {args.seed} · identical split across variants", "",
          "| Variant | Accuracy | Precision | Recall | **Macro-F1** |", "|---|---|---|---|---|"]
    for _, r in out.iterrows():
        md.append(f"| {r['variant']} | {r['accuracy']:.4f} | {r['precision_macro']:.4f} "
                  f"| {r['recall_macro']:.4f} | **{r['f1_macro']:.4f}** |")
    (RESULTS / "transformer_ablation.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + out.to_string(index=False))
    print(f"\nSaved -> results/transformer_ablation.csv | .md")


if __name__ == "__main__":
    main()
