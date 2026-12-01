# FinSearch Handbook

The complete reference for the FinSearch project: what it is, the theory behind it, how every part of the code
works, what we measured, how to run everything, and how to answer questions about it.

Every number in this handbook comes from the saved results on the project laptop or was computed from the real
corpus with the project's own code. Final results are in `outputs/presentation/` (dev experiments, the follow-up
test run, latency, analysis); the original project run is kept in `outputs/baseline_eval.json` and
`outputs/fusion_tuning_dev.json` for comparison. Nothing is copied from papers or from other
projects.

## Chapters

| # | Chapter | Read it when you want to know… |
|---|---|---|
| 1 | [Project overview](01_project_overview.md) | What the project is, why it exists, what is in and out of scope, the one-paragraph story |
| 2 | [IR fundamentals](02_ir_fundamentals.md) | The theory from zero: documents, queries, relevance, tokens, vectors, TF-IDF, BM25, embeddings, fusion, with worked examples |
| 3 | [The dataset: FiQA-2018](03_dataset.md) | What the data looks like, the files, the splits, the statistics, the quirks, how it is validated |
| 4 | [Architecture and code walkthrough](04_architecture_and_code.md) | Every folder and file, what each function does, how data flows from a question to a ranked list |
| 5 | [Retrieval models in depth](05_retrieval_models.md) | Exactly how TF-IDF, BM25, Dense, RRF and weighted fusion compute their scores, with real numbers from this corpus |
| 6 | [Evaluation methodology](06_evaluation.md) | Every metric with hand calculations, the dev/test protocol, the significance test, timing, label-leakage prevention |
| 7 | [Experiments and results](07_experiments_and_results.md) | Preprocessing ablation, BM25 grid, fusion and depth tuning, hyperparameter provenance, final results, confidence intervals, significance, latency, error analysis, demo questions, limitations |
| 8 | [The web application](08_web_app_guide.md) | Every page, every control, how to read every chart, and why the UI is built the way it is |
| 9 | [Workflows and commands](09_workflows_and_commands.md) | Step-by-step recipes: setup, reproduce, change settings, add a model, regenerate figures, deploy; output file formats |
| 10 | [Testing and reproducibility](10_testing_and_reproducibility.md) | What the tests check, how they run offline, the guarantees that make results trustworthy |
| 11 | [Viva and FAQ](11_viva_and_faq.md) | 75 likely questions with model answers, from basic to tricky |
| 12 | [Glossary](12_glossary.md) | Every term in one place |

## Suggested reading paths

- **15 minutes before the presentation:** Chapter 1, the "Numbers to remember" table in Chapter 7, then
  skim Chapter 11.
- **To really understand the project:** Chapters 2 → 5 → 6 → 7, in that order.
- **To change or extend the code:** Chapters 4 → 9 → 10.
- **To set it up on another laptop:** [NEW_MACHINE_SETUP.md](../NEW_MACHINE_SETUP.md). To publish it online:
  [DEPLOYMENT.md](../DEPLOYMENT.md). For the presentation: the app's Presentation page and its speaking script, [script.md](../script.md).

## The other documents in `docs/`

The handbook explains; these shorter documents are the precise specifications it builds on:

| Document | Content |
|---|---|
| [ARCHITECTURE.md](../ARCHITECTURE.md) | Module boundaries and exact model formulas |
| [DATASET.md](../DATASET.md) | Loader contract and measured dataset statistics |
| [EVALUATION.md](../EVALUATION.md) | Metric definitions, timing and report contents |
| [RESULTS.md](../RESULTS.md) | The verified execution record with every table |
| [FUTURE_WORK.md](../FUTURE_WORK.md) | What is not implemented and why it would be next |
| [script.md](../script.md) | Speaking script for the Presentation page, live demo steps, short version, fallback plan and viva answers |
| [PRESENTATION_GUIDE.md](../PRESENTATION_GUIDE.md) | One-page checklist before presenting |
| [NEW_MACHINE_SETUP.md](../NEW_MACHINE_SETUP.md) | Running the project on another laptop after cloning |
| [DEPLOYMENT.md](../DEPLOYMENT.md) | Publishing the app on Hugging Face Spaces |
