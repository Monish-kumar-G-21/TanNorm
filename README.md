# TanNorm

**Tamil-English Code-Mixed Sentiment Analysis with Intensity-Preserving Normalization**

TanNorm is a Natural Language Processing course prototype (ISWE310L), developed for Integrated M.Tech Software Engineering at VIT Vellore. It investigates whether reducing spelling variation in romanized Tamil helps sentiment classification, and whether extracting emotional intensity before normalization preserves useful information.

## Problem

Tamil-English social-media text frequently contains multiple spellings of the same word, e.g. `padam`, `patam`, `paadam`. Naive preprocessing can also erase useful emphasis such as elongation, repeated punctuation, capital letters and emojis. TanNorm addresses both issues in one experimental pipeline.

## Architecture

```mermaid
flowchart TD
    A[Raw Tamil-English comment] --> B[Extract intensity from original text]
    A --> C[Clean noise and collapse elongation]
    C --> D[Map spelling variants using train-only dictionary]
    D --> E[Normalized text]
    B --> F[Intensity vector and discrete token]
    E --> G[Word and character TF-IDF]
    F -->|intensity token| G
    F --> H[Standardized numeric features]
    G --> I[Logistic regression classifier]
    H --> I
    I --> J[Positive / Negative / Neutral / Mixed]
```

Example input: `padam semmaaaa nallaa irukku!!! 😍`

The normalized text is `padam semma nalla irukku emojipos`. The original elongation and punctuation counts are retained separately in the intensity vector.

## Key features

- **Intensity extraction:** ten features capture repeated letters, capitalization, punctuation, emoji and intensifiers before cleaning.
- **Rule-based processing:** noise removal, elongation collapse and phonetic keys for clustering romanized spellings.
- **Variant dictionary:** train-only vocabulary mining using phonetic grouping, edit distance and frequency-based canonical selection.
- **Fair ablation:** compares three input representations with the same train/test split and classifier family per seed.
- **Learning curves:** investigates whether normalization helps in low-resource settings.
- **Demo interfaces:** Streamlit web UI and command-line inference, including a confidence estimate from the demo classifier.

## Data and reproducibility

This repository ships **only the generated sample dataset**, not the original Tamil social-media corpus. The sample is a synthetic stand-in with 2,400 generated rows across four classes. After label harmonization and text deduplication the pipeline retains 2,220 rows (1,554 train, 222 validation, 444 test). The generator uses a fixed seed and includes spelling variation, class overlap and injected label noise.

The original academic project references DravidianCodeMix (Chakravarthi et al., 2020); the supplied corpus files are intentionally excluded because redistribution rights were not established. Obtain any real corpus separately under its applicable terms. Prepare a CSV or TSV with **text** and **label** headers and pass the file via `--input`. Do not commit downloaded corpus files or personal data.

## Experimental results (synthetic sample only)

Five seeds (42–46), stratified splits, word and character TF-IDF with logistic regression. The dictionary, vectorizer and feature scaler are fitted on training data only.

| Input variant | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| V1 — Raw text | **89.32%** | **0.8769** |
| V2 — TanNorm normalization | 88.06% | 0.8608 |
| V3 — TanNorm + intensity | 88.51% | 0.8664 |

![Ablation comparison](results/ablation_chart.png)

Raw text performs best at full training size. Intensity features recover some of the macro-F1 lost by normalization (+0.0056 over V2), but do not surpass the raw baseline. This is a useful negative result rather than a claimed overall accuracy improvement.

![Low-resource learning curve](results/learning_curve.png)

At 100 and 150 training examples, V2 exceeds raw macro-F1 by approximately 0.031 and 0.022, respectively. The benefit is smaller or disappears as training data grows. This observed pattern on synthetic data is a motivation for real-corpus evaluation, not evidence of generalization.

Additional experiment outputs: [ablation table](results/ablation_results.md), [per-seed results](results/ablation_runs_all_seeds.csv), [learning curve data](results/learning_curve.csv) and [per-class metrics](results/per_class_report.txt). Confusion matrices represent the last seed rather than an aggregate.

## Run locally

Use Python 3.12 and install the project dependencies. The core scientific package versions are pinned to the environment used to reproduce the reported experiments.

```bash
python -m venv .venv
```

Activate on Windows PowerShell with `.\.venv\Scripts\Activate.ps1`, or on macOS/Linux with `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python scripts/00_make_sample_dataset.py
python scripts/01_build_dictionary.py
python scripts/02_run_ablation.py --seeds 5
python scripts/03_learning_curve.py --seeds 5
```

Launch the demo:

```bash
streamlit run scripts/demo_app.py
```

Or try the CLI (no Streamlit required):

```bash
python scripts/demo_cli.py --predict "padam semmaaaa nallaa irukku!!! 😍"
```

An optional transformer experiment is supplied as `scripts/04_finetune_transformer.py` (XLM-R or multilingual BERT). It requires additional packages and preferably a GPU. No transformer evaluation results or trained transformer weights are included here.

## Repository structure

```text
TanNorm/
├── src/tannorm/        Normalization, intensity, dictionary and dataset modules
├── scripts/            Dataset generation, training, ablation and demo entry points
├── data/               Synthetic sample and generated spelling dictionary
├── results/            Experiment tables, reports and plots
├── tests/              Pipeline and data integrity tests
├── .github/workflows/  Continuous integration
└── requirements.txt
```

Run tests from the repository root with `python -m unittest discover -s tests -v`.

## Scope and limitations

- The reported experiments use generated data, not the real DravidianCodeMix corpus.
- The main validated classifier is TF-IDF + logistic regression. The transformer script is optional and has not been evaluated in this repository.
- The rules focus on romanized Tamil; native-script and other language inputs require separate validation.
- Classifier probabilities are not calibrated guarantees and this is an educational prototype, not a production sentiment API.

## Academic context

Natural Language Processing (ISWE310L) — VIT Vellore, seventh-semester course project. Monish Kumar G contributed as a member of the academic project team, using AI-assisted implementation. This portfolio version preserves the original code and experiments while adding documentation, tests, data safeguards and accurate experiment reporting.
