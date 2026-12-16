# TanNorm — Ablation Results

Model: `logreg` (TF-IDF word 1-2 + char\_wb 2-5) · mean over 5 seeds · identical stratified split per seed

| Variant | Accuracy | Precision (macro) | Recall (macro) | **Macro-F1** |
|---|---|---|---|---|
| V1 — Raw text | 0.8932 | 0.8800 | 0.8752 | **0.8769** |
| V2 — TanNorm normalized | 0.8806 | 0.8656 | 0.8582 | **0.8608** |
| V3 — TanNorm + intensity features | 0.8851 | 0.8722 | 0.8630 | **0.8664** |

Baseline macro-F1 (V1): 0.8769

- V2 — TanNorm normalized: **-0.0160** macro-F1 vs raw
- V3 — TanNorm + intensity features: **-0.0105** macro-F1 vs raw