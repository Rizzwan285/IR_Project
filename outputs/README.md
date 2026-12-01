# Generated artifacts

Original project run (kept unchanged for comparison):

- `baseline_eval.json` / `.csv`, the test-split benchmark of all five models with the original settings, including per-query rankings (top 100), per-query metrics and latencies.
- `dev/baseline_eval.json`, the original dev-split baseline run used for its fusion tuning.
- `fusion_tuning_dev.json`, the original dev sweep of the RRF constant and the weighted-fusion weight.
- `figures/`, eight PNG + SVG charts of the original run.
- `original/`, a safety copy of the files above.

Presentation branch (`presentation/`):

- `preprocessing_ablation_dev_*.json`, `bm25_grid_dev.json`, `fusion_tuning_dev.json`: dev experiments.
- `dev/baseline_eval.json`: the final configuration on dev; `baseline_eval.json` / `.csv`: the final configuration on test (follow-up evaluation).
- `latency_test.json`, `analysis_test.json`, `illustrations.json`, `bm25_equivalence.json`, `figures/`, `logs/`.

Shared: `dataset_summary.json`, actual dataset statistics from `python -m src.inspect_dataset`.

Use different output directories to preserve experiments. `smoke/` is reserved for a small development-query run over the full corpus and must not be confused with final test evaluation. Generated data is ignored by Git. Verified summary results are documented in the main README and `docs/RESULTS.md`.
