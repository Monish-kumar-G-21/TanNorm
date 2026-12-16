# TanNorm demo walkthrough

1. **Reproduce the synthetic sample and dictionary**

   ```bash
   python scripts/00_make_sample_dataset.py
   python scripts/01_build_dictionary.py
   ```

   With the default seed, the training split yields 111 variant spellings mapped across 56 clusters.

2. **Explore the normalization and intensity signal**

   ```bash
   python scripts/demo_cli.py --predict "padam semmaaaa nallaa irukku!!! 😍"
   ```

   Examine the original and normalized text, the intensity features, the token changes and predicted class. Notice that punctuation and elongation are measured before cleanup.

3. **Compare three variants**

   ```bash
   python scripts/02_run_ablation.py --seeds 5
   ```

   Inspect the results table and chart in `results/`. Raw text has the highest full-data macro-F1; adding intensity to normalized text recovers part of the normalization loss.

4. **Explore low-resource performance**

   ```bash
   python scripts/03_learning_curve.py --seeds 5
   ```

   Compare macro-F1 at each training size. The default maximum request of 1,800 is capped to the actual 1,554 available training examples. Normalization helps at some settings, notably 100 and 150 examples, but not at all sizes.

5. **Launch the interactive demo**

   ```bash
   streamlit run scripts/demo_app.py
   ```

   Try examples with different spellings, mixed sentiment, caps and emoji. The demo trains on generated data and is intended for learning, not production use.
