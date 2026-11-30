# Generated artifacts

- `baseline_eval.json` / `.csv` — the test-split benchmark of all five models, including per-query rankings (top-100), per-query metrics and latencies.
- `dev/baseline_eval.json` — the dev-split baseline run whose rankings are used for fusion tuning.
- `fusion_tuning_dev.json` — the full dev sweep of the RRF constant and the weighted-fusion weight, with the chosen values.
- `dataset_summary.json` — actual dataset statistics from `python -m src.inspect_dataset`.
- `figures/` — eight PNG + SVG charts from `python -m src.evaluation.visualizations`, ready for slides.

Use different output directories to preserve experiments. `smoke/` is reserved for a small development-query run over the full corpus and must not be confused with final test evaluation. Generated data is ignored by Git. Verified summary results are documented in the main README and `docs/RESULTS.md`.
