# Generated artifacts

The benchmark writes `baseline_eval.json` (including per-query rankings and metrics) and `baseline_eval.csv`. Inspection writes `dataset_summary.json`; visualization writes six PNG and six SVG charts to `figures/`.

Use different output directories to preserve experiments. `smoke/` is reserved here for a small development-query run over the full corpus and must not be confused with final test evaluation. Generated data is ignored by Git. Verified summary results are documented in the main README and `docs/RESULTS.md` after execution.
