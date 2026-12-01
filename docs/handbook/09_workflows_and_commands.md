# 9. Workflows and commands

All commands run from the repository root with the virtual environment's Python. On Linux/macOS either
activate it (`source .venv/bin/activate`, then `python …`) or call `.venv/bin/python …` directly; on Windows use
`.venv\Scripts\python.exe …`.

## 9.1 Everyday tasks

| I want to… | Command |
|---|---|
| Start the app | `./run_app.sh` (Linux/macOS) · `run_app.bat` (Windows) · or `python -m streamlit run src/ui/app.py` |
| Start it on another port | `PORT=8502 ./run_app.sh` |
| Run all tests (offline, ~12 s) | `python -m pytest -q` |
| See which data/cache/report files are present | `python scripts/artifacts.py check` |
| Regenerate the slide figures | `python -m src.evaluation.visualizations` |
| Re-compute dataset statistics | `python -m src.inspect_dataset` |

The launchers switch to offline mode (`HF_HUB_OFFLINE=1`) when the MiniLM checkpoint is already in the local
Hugging Face cache, so a flaky network cannot stall the start.

## 9.2 Workflow: first-time setup

Full instructions for every operating system are in [NEW_MACHINE_SETUP.md](../NEW_MACHINE_SETUP.md). In short:

```bash
git clone https://github.com/Rizzwan285/IR_Project.git && cd IR_Project
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # macOS: pip install torch
python -m pip install -r requirements.txt
# Then EITHER copy the prepared data bundle (fast):
python scripts/artifacts.py unpack finsearch-artifacts.zip
# OR rebuild everything (§9.3, ~1 hour on CPU).
./run_app.sh
```

## 9.3 Workflow: reproduce every result from scratch

```bash
# 1. Download and validate the dataset, write its statistics
python -m src.inspect_dataset
python -m nltk.downloader wordnet omw-1.4          # only needed for the lemmatization ablation

# 2. DEV experiments (the first Dense run encodes the corpus: ~40 min on CPU, then cached)
python -m src.evaluation.presentation_experiments equivalence    # inverted BM25 == rank_bm25
python -m src.evaluation.presentation_experiments ablation       # preprocessing at k1 = 1.5, b = 0.75
python -m src.evaluation.presentation_experiments bm25-grid --preprocessing stopwords+stemming
python -m src.evaluation.presentation_experiments ablation --k1 1.0 --b 0.5     # robustness check
python -m src.evaluation.presentation_experiments fusion --preprocessing stopwords+stemming --k1 1.0 --b 0.5
#    The chosen values are printed and saved in outputs/presentation/*.json. If they differ from config.py
#    (e.g. another encoder), copy them into config.py BEFORE step 3. A test checks that they agree.

# 3. Final configuration: dev (for the record) and test (follow-up evaluation)
python -m src.evaluation.run_baselines --split dev  --output-dir outputs/presentation/dev
python -m src.evaluation.run_baselines --split test --output-dir outputs/presentation

# 4. Latency benchmark and analysis (intervals, Holm, error analysis, demo questions, illustrations)
python -m src.evaluation.presentation_experiments latency
python -m src.evaluation.presentation_experiments analysis

# 5. Figures (PNG/SVG for slides)
python -m src.evaluation.visualizations --report outputs/presentation/baseline_eval.json --output-dir outputs/presentation/figures --tuning outputs/presentation/fusion_tuning_dev.json
python -m src.evaluation.presentation_figures
```

The original project's runs can still be reproduced with the original commands: `run_baselines --split dev
--models tfidf bm25 dense --output-dir outputs/dev`, then `python -m src.evaluation.tune_fusion` (it uses
`ORIGINAL_SETTINGS`), with `config.py` temporarily set back to the original values.

The thread variables keep the run from oversubscribing CPU cores; they are optional. TF-IDF and BM25 results
reproduce exactly; Dense can differ in the last float32 digit across machines (harmless; see Chapter 10).

## 9.4 Command reference

### `python -m src.evaluation.run_baselines`

| Option | Default | Meaning |
|---|---|---|
| `--split` | `test` | `train`, `dev` or `test` |
| `--models` | all five | any of `tfidf bm25 dense hybrid_rrf hybrid_weighted` |
| `--k-values` | `1 3 5 10 20 100` | cutoffs; rankings are retrieved to the largest |
| `--data-dir` | `data` | parent folder of `fiqa/` |
| `--output-dir` | `outputs` | where `baseline_eval.json/.csv` are written (overwrites!) |
| `--dense-model` | `sentence-transformers/all-MiniLM-L6-v2` | any sentence-transformers model ID |
| `--dense-revision` | pinned for the default model | checkpoint revision |
| `--skip-dense` | off | skip Dense **and both hybrids** (recorded as skipped) |
| `--batch-size` | 64 | encoding batch size |
| `--device` | `cpu` | `cpu`, `cuda`, `mps` |
| `--cache-dir` | `.cache/embeddings` | embedding cache location |
| `--max-queries N` | all | **smoke run**: first N question IDs only, full corpus; the report is labelled as a smoke run |
| `--no-download` | off | fail instead of downloading a missing dataset |

Exit code is non-zero if any requested model failed (the successful ones are still saved).

### `python -m src.evaluation.presentation_experiments STEP`

Steps: `equivalence`, `ablation`, `bm25-grid`, `fusion`, `latency`, `analysis` (see §9.3). Options:
`--preprocessing` (one of default, stopwords, stemming, lemmatization, stopwords+stemming,
stopwords+lemmatization), `--k1`, `--b`, `--repeats` and `--warmup` (latency), `--limit` (equivalence on the
first N questions). Writes JSON to `outputs/presentation/`.

### `python scripts/check_demo.py`

The pre-presentation check: dataset, saved results and embedding cache present; MiniLM loads without internet;
each verified demo question still gives the expected first relevant rank for BM25, Dense and Hybrid Weighted.
Prints OK or FAIL per line and exits non-zero on any failure. Takes under a minute.

### `python -m src.evaluation.tune_fusion`

| Option | Default | Meaning |
|---|---|---|
| `--dev-report` | `outputs/dev/baseline_eval.json` | must be a dev-split report with BM25 and Dense (refuses other splits) |
| `--data-dir` | `data` | for the dev judgments |
| `--output` | `outputs/fusion_tuning_dev.json` | the full sweep and the chosen values |

### `python -m src.evaluation.visualizations`

| Option | Default | Meaning |
|---|---|---|
| `--report` | `outputs/baseline_eval.json` | report to plot |
| `--output-dir` | `outputs/figures` | PNG + SVG output |
| `--cutoff` | 10 | cutoff for the bar chart and scatter |
| `--tuning` | `outputs/fusion_tuning_dev.json` | adds the dev-sweep figure if present |

Figures: `metrics_comparison`, `ndcg_at_k`, `precision_recall`, `map_mrr`, `quality_latency`,
`initialization_time`, `agreement_overlap`, `fusion_tuning_dev` (each `.png` and `.svg`).

### `python -m src.inspect_dataset`

`--data-dir`, `--output-dir`, `--no-download`. Prints and saves `dataset_summary.json`.

### `python scripts/artifacts.py`

`check` · `pack [output.zip]` · `unpack archive.zip`, moves the git-ignored data, embedding cache and reports
between machines (standard library only, works before installing anything).

### `python deploy/huggingface/deploy_space.py`

`[--push USER/SPACE] [--private] [--target DIR]`, stages a Hugging Face Space folder and optionally uploads it.
See [DEPLOYMENT.md](../DEPLOYMENT.md).

## 9.5 Recipes for changing things

### Change BM25's k1 or b

Edit `bm25_k1` / `bm25_b` in `config.py`, then re-run the evaluation. To do it properly, use the dev grid
(`presentation_experiments bm25-grid`), pick the best, then evaluate test. The hybrids use the same BM25
settings, so re-run the `fusion` step afterwards. Restart the app: BM25 indexes are built in memory from
`config.py`, so an old index is never reused.

### Turn on stopword removal or stemming

The final configuration already removes stopwords and stems (`LEXICAL_PREPROCESSING` in `config.py`). To compare
alternatives, run `presentation_experiments ablation`. Preprocessing affects TF-IDF and BM25 only (Dense uses raw
text). Lemmatization additionally needs `python -m nltk.downloader wordnet`. The
setting is recorded in every report.

### Try a different embedding model

```bash
python -m src.evaluation.run_baselines --split dev --models dense --dense-model sentence-transformers/multi-qa-MiniLM-L6-cos-v1 --output-dir outputs/dev_other
```

A new model means a new cache key, so the corpus is re-encoded (expect tens of minutes on CPU for small models).
To use it in the app, change `dense_model` and `dense_revision` in `config.py`, then redo the dev tuning and the
test run.

### Add a new retrieval model (e.g. query likelihood)

1. Create `src/base_models/my_model.py` with a class extending `BaseRetriever`. Its constructor takes the corpus
   (and settings); `retrieve(query, k)` returns `top_k(self.doc_ids, scores, k)` so ordering and ties follow the
   contract. Return `[]` for an empty query.
2. Export it in `src/base_models/__init__.py`.
3. In `src/evaluation/baselines.py`: add the name to `BASELINE_NAMES`, a branch in `build_retriever`, and its
   description in `model_metadata`.
4. For display: add a label in `MODEL_LABELS` (`src/ui/report_service.py`); order, colour, family and blurb in
   `src/ui/theme.py` (`MODEL_ORDER`, `MODEL_COLORS`, `MODEL_FAMILY`, `MODEL_BLURBS`); colour and label in
   `src/evaluation/visualizations.py`. Pick a colour from the validated palette order.
5. Add it to the parametrised fixture in `tests/test_retrievers.py` so it is checked against the shared
   contract, and update the model counts asserted in `tests/test_evaluation.py`.
6. Run dev → (tune if it has parameters) → test → figures.

### Re-tune the fusion

Re-run the `fusion` step of §9.3, then step 3. Never choose α or k by looking at test numbers.

### Run a quick smoke test of the pipeline

```bash
python -m src.evaluation.run_baselines --split dev --max-queries 5 --output-dir outputs/smoke
```

Five questions, full corpus, labelled `smoke-query-subset-full-corpus`. Never present its numbers as results.

## 9.6 Output files and their formats

| File | Producer | Contents |
|---|---|---|
| `outputs/baseline_eval.json` | `run_baselines` | The full report (below) |
| `outputs/baseline_eval.csv` | `run_baselines` | One row per model: settings + macro metrics (for spreadsheets) |
| `outputs/dev/baseline_eval.json` | `run_baselines --split dev` | Dev rankings used by tuning |
| `outputs/fusion_tuning_dev.json` | `tune_fusion` | `rrf_grid`, `weighted_grid` (all metrics per setting), `chosen`, `dev_baselines`, protocol notes |
| `outputs/dataset_summary.json` | `inspect_dataset` | Dataset statistics |
| `outputs/figures/*.png/.svg` | `visualizations` | Slide-ready charts |
| `.cache/embeddings/<sha256>.npz` | `DenseRetriever` | `embeddings` (57,638 × 384 float32) + `metadata` (cache identity) |

### Structure of `baseline_eval.json`

```text
{
  schema_version, created_at_utc,
  dataset, split, mode,                         # mode: full-split-full-corpus | smoke-query-subset-full-corpus
  documents, evaluated_queries, available_evaluable_queries,
  corpus_sha256, queries_sha256, qrels_sha256,  # detect any data change
  query_ids, excluded_no_positive_qrels, unjudged_query_count,
  k_values, settings, timing_definition, metric_policy,
  environment: { python, platform, processor, logical_cpus, packages{…}, hardware{cpu_model, system_memory},
                 thread_environment{…} },
  models: [
    { model, family, checkpoint, revision, preprocessing, hyperparameters,
      status,                                   # success | failed | skipped
      error,                                    # reason when not success
      metrics: { "Precision@1": …, …, "nDCG@100": … },          # macro averages
      per_query: { "<qid>": { "nDCG@10": …, … } },              # every metric per question
      rankings:  { "<qid>": [["<doc_id>", score], …100] },      # top-100 per question
      query_latencies_ms: { "<qid>": … },
      initialization_seconds, retrieval_seconds,
      query_latency_mean_ms, query_latency_median_ms, query_latency_p95_ms,
      embedding_cache_hit }
  ]
}
```

Load it with `json.load` and every table in this handbook can be recomputed, `src/ui/report_service.py` shows
how.

## 9.7 Moving to another machine and deploying

- **Another laptop:** [NEW_MACHINE_SETUP.md](../NEW_MACHINE_SETUP.md), clone, install, unpack the
  `finsearch-artifacts.zip` bundle (made with `scripts/artifacts.py pack`).
- **Public website:** [DEPLOYMENT.md](../DEPLOYMENT.md), Hugging Face Spaces (free, Docker). Vercel/Netlify
  cannot host it (serverless functions cannot keep a Python server with a websocket and 1.2 GB of models in
  memory).
- **Docker locally:** the root `Dockerfile` builds a self-contained image (`docker build -t finsearch .` then
  `docker run -p 8501:8501 finsearch`); it needs the embedding cache and reports present in the build folder.
