# 4. Architecture and code walkthrough

## 4.1 Design principles

Five rules shape the whole code base. Knowing them makes every file easier to read.

1. **One retriever contract.** Every model, simple or hybrid, implements
   `retrieve(query: str, k: int) -> list[tuple[str, float]]`: the top-*k* passage IDs with scores, sorted by
   descending score and then ascending ID (a deterministic tie-break). The evaluator, the app and the fusion
   code depend only on this contract, never on a specific model.
2. **Models see only the corpus.** Factories receive `(corpus, settings)` and nothing else. Relevance
   judgments live exclusively on the evaluation side.
3. **One source of configuration.** Every default is in `config.py`; every effective setting is written into
   each report.
4. **Logic outside the UI.** Retrieval, metrics, report parsing and analysis are plain Python modules,
   testable without Streamlit. Page code only renders.
5. **Fail loudly, never invent.** Bad data raises an error with file and line; a model that fails is recorded
   as `failed` with its error, never as a score of zero.

## 4.2 Repository map

```
IR_Project/
├── config.py                  All defaults: preprocessing, BM25 k1/b, model + pinned revision, fusion α and k
├── pyproject.toml             Python version range and pytest settings
├── requirements.txt           Application libraries (pinned)
├── requirements.lock          Exact verified environment (every package, CPU PyTorch)
├── run_app.sh / run_app.bat   One-command launchers (Linux/macOS, Windows)
├── Dockerfile, .dockerignore  Self-contained container image of the app
├── .streamlit/config.toml     Fixed light theme, colours, server settings
│
├── src/
│   ├── data_loader.py         Download + strict validation of FiQA; corpus-only vs evaluation loading
│   ├── inspect_dataset.py     Dataset statistics → outputs/dataset_summary.json
│   ├── preprocessing.py       Lexical tokenizer (lowercase, regex, optional stopwords/stemming/lemmas)
│   │
│   ├── base_models/           THE RETRIEVERS
│   │   ├── base.py            BaseRetriever: the abstract retrieve() contract
│   │   ├── utils.py           Shared helpers: text extraction, ID sorting, top_k, corpus fingerprint
│   │   ├── tfidf.py           TfidfRetriever (scikit-learn)
│   │   ├── bm25.py            BM25Retriever (inverted index, rank_bm25 formula)
│   │   ├── dense.py           DenseRetriever (sentence-transformers) + content-addressed embedding cache
│   │   └── hybrid.py          HybridRetriever + pure fusion functions (RRF, min-max, weighted)
│   │
│   ├── evaluation/            MEASURING THE RETRIEVERS
│   │   ├── metrics.py         P, R, F1, MRR, MAP, nDCG per query + macro average
│   │   ├── baselines.py       Model factories, timed benchmark runner, environment record, JSON/CSV writer
│   │   ├── run_baselines.py   CLI for the benchmark
│   │   ├── tune_fusion.py     CLI: sweep fusion settings on DEV rankings
│   │   ├── analysis.py        Paired randomization test, wins/ties/losses, top-k overlap
│   │   └── visualizations.py  Slide figures (PNG + SVG) from a saved report
│   │
│   └── ui/                    THE STREAMLIT APP
│       ├── app.py             Entry point: page config, sidebar navigation, routing
│       ├── resources.py       Cached loading of corpus, models, reports, analyses
│       ├── search_service.py  Live search wrapper: timing, hybrid breakdown, highlighting, agreement
│       ├── report_service.py  Report → tables (pandas) for the dashboard; headline numbers
│       ├── theme.py           CSS, colours, HTML components (cards, KPI tiles, result cards)
│       ├── charts.py          Altair chart builders with one consistent style
│       └── views/             One module per page
│           ├── common.py      Shared query controls, example questions, result-list rendering
│           ├── overview.py · search.py · compare.py · explorer.py
│           └── dashboard.py · methods.py · dataset.py
│
├── tests/                     offline tests (synthetic corpus, mocked neural encoder)
├── scripts/artifacts.py       Pack/unpack the git-ignored data, cache and reports as one zip
├── deploy/huggingface/        Dockerfile, Space card and upload script for Hugging Face Spaces
├── docs/                      Specifications + this handbook
│
├── data/            (git-ignored)  data/fiqa/: the dataset
├── .cache/          (git-ignored)  .cache/embeddings/*.npz: dense passage vectors (85 MB)
└── outputs/         (git-ignored)  reports, tuning sweep, figures
```

## 4.3 The two data flows

### Flow A: a live search in the app

```mermaid
sequenceDiagram
    participant U as User
    participant P as Page (views/search.py)
    participant R as resources.py (cache)
    participant S as SearchService
    participant M as Retriever
    U->>P: types question, presses Enter
    P->>R: service(model, data_dir)
    R-->>R: corpus + retriever built once (st.cache_resource)
    R->>S: SearchService(corpus, retriever)
    P->>S: search(question, k)
    S->>M: explain(question, k) for hybrids, else retrieve(question, k)
    M-->>S: [(passage_id, score), …] (+ component ranks for hybrids)
    S-->>P: SearchResponse: results with passage text, latency
    P-->>U: result cards with highlighted words and score bars
```

No relevance judgment is touched anywhere in this flow (`load_corpus` never reads qrels).

### Flow B: a benchmark run

```mermaid
flowchart TD
    A[run_baselines CLI] --> B[load_fiqa split: corpus, queries, qrels]
    B --> C{for each model}
    C --> D[factory corpus, settings → retriever<br/>timed: initialization]
    D --> E[retrieve every query to depth 100<br/>timed: per-query latency]
    E --> F[evaluate_rankings rankings, qrels]
    F --> G[macro + per-query metrics]
    G --> H[save_report → baseline_eval.json / .csv]
    H --> I[visualizations → figures]
    H --> J[app: dashboard, explorer, overview]
```

Qrels enter only at step F. The factory at step D receives the corpus and the settings, nothing else.

## 4.4 Module by module

### `config.py`

A frozen dataclass `Settings` holds every default, exposed as `DEFAULTS`:

| Setting | Value | Meaning |
|---|---|---|
| `preprocessing` | lowercase, `\b\w+\b`, stopwords removed, Porter stemming (dev ablation; original: neither) | Lexical tokenizer configuration |
| `k_values` | (1, 3, 5, 10, 20, 100) | Evaluation cutoffs |
| `bm25_k1`, `bm25_b`, `bm25_epsilon` | 1.0, 0.5, 0.25 | k1 and b from the dev grid (original: library defaults 1.5, 0.75); epsilon is the library default |
| `dense_model`, `dense_revision` | all-MiniLM-L6-v2 @ `c9745ed1…` | Exact, immutable model version |
| `batch_size` | 64 | Passages per encoding batch |
| `device` | `cpu` (override: env `FINSEARCH_DEVICE=cuda\|mps\|auto`) | CPU by default so the shipped embedding cache is reused on any laptop |
| `cache_dir` | `.cache/embeddings` | Where passage vectors are stored |
| `fusion_candidate_k` | 200 | Candidates each component proposes to fusion (dev; original 100) |
| `rrf_k` | 5 | RRF constant, chosen on dev |
| `hybrid_alpha` | 0.4 | BM25 weight in weighted fusion, chosen on dev (original 0.3) |

`ORIGINAL_SETTINGS` keeps the first project run's values, and `PRESENTATION_DIR` (`outputs/presentation`)
is where the final results live. Frozen means settings cannot be changed by accident at runtime; CLI overrides create a modified copy with
`dataclasses.replace`, and the copy is serialized into the report.

### `src/preprocessing.py`: `TextPreprocessor`

A callable: `TextPreprocessor(config)(text) -> list[str]`. Lowercases, applies the regex, then optionally
removes scikit-learn's English stopwords, applies the Porter stemmer or the WordNet lemmatizer (mutually
exclusive; lemmatization checks that the WordNet data is installed and explains how to get it). Stems and
lemmas are memoised per distinct word (the output is identical; the corpus has only about 80,000 distinct
words but 8 million tokens). `steps(text)` returns every intermediate stage (used by the Presentation page) and
`normalize_word(word)` gives one word's index form (used for highlighting).

### `src/base_models/utils.py`

| Function | Purpose |
|---|---|
| `validate_k(k)` | k must be a positive integer (booleans rejected, since `True == 1` in Python) |
| `validate_query(query, k)` | Validates k; returns False for an empty/whitespace query (→ no hits) |
| `document_text(doc)` | `title + " " + text` (titles are empty in FiQA, so effectively the text) |
| `corpus_ids(corpus)` | Sorted list of IDs: every model stores IDs in this order, which defines tie-breaking |
| `corpus_fingerprint(corpus)` | SHA-256 over sorted (ID, text) pairs: detects any change to the corpus |
| `top_k(doc_ids, scores, k)` | Stable descending sort of a score vector → top-k (ID, score) pairs; rejects NaN/inf |

### `src/base_models/tfidf.py`, `bm25.py`, `dense.py`, `hybrid.py`

Covered formula by formula in [Chapter 5](05_retrieval_models.md). Implementation essentials:

- **TfidfRetriever:** fits a scikit-learn `TfidfVectorizer` (with the project tokenizer as analyzer, L2 norm,
  float32) once; a query is one sparse vector; scores = sparse matrix × vector. Only one N×1 score vector is
  ever dense.
- **BM25Retriever:** tokenizes every passage once and builds an `InvertedBM25` index: for every term a
  postings list (which passages contain it and how often), its document frequency and IDF, plus each passage's
  length. A query adds, term by term, exactly the value `rank_bm25.BM25Okapi.get_scores` would add, but only
  for passages in the term's postings. Scores are bit-identical to `rank_bm25` and a query takes about 2 ms
  instead of about 106 ms. `engine="rank_bm25"` keeps the original library path. A query with no known term
  returns no hits. `explain_document()` gives each term's tf, df, IDF and contribution.
- **DenseRetriever:** loads the pinned SentenceTransformer, encodes the corpus in batches of 64 into one
  float32 matrix (57,638 × 384 ≈ 84 MB), L2-normalises it, and stores it in a **content-addressed cache**
  (§4.5). A query is encoded, normalised and scored with one matrix-vector product.
- **HybridRetriever:** holds two already-built retrievers, asks each for its top `candidate_k` (200), fuses
  with `fuse()`. `explain()` returns per-component ranks, raw and normalized scores, list minimum and maximum,
  and contributions, shown in the app's "Why this result?" panel. TF-IDF also has `explain_document()`.

### `src/evaluation/metrics.py`: `evaluate_rankings(qrels, rankings, k_values)`

Validates the inputs (binary labels, sorted rankings, no duplicates), computes Precision, Recall, MAP and nDCG
with `pytrec_eval` (the reference `trec_eval` implementation), computes F1 and MRR from the same lists, and
returns `(macro_metrics, per_query_metrics, excluded_query_ids)`. Details in Chapter 6.

### `src/evaluation/baselines.py`

| Function | Purpose |
|---|---|
| `build_retriever(name, corpus, settings)` | The factory: `tfidf`, `bm25`, `dense`, `hybrid_rrf`, `hybrid_weighted` |
| `build_hybrid(name, lexical, semantic, settings)` | Wraps two existing retrievers with the configured fusion |
| `model_metadata(name, settings)` | Checkpoint, preprocessing and hyperparameters recorded per model |
| `environment()` | Python, platform, CPU, memory, thread variables, versions of 10 key packages |
| `run_baselines(corpus, queries, qrels, …)` | Validates inputs; for each model: build (timed) → retrieve every query to depth max(k) (each timed) → evaluate; records failures and skips; returns the report dict |
| `save_report(report, output_dir)` | Writes `baseline_eval.json` (everything) and `baseline_eval.csv` (one row per model) |

`MODEL_NAMES = ("tfidf", "bm25", "dense", "hybrid_rrf", "hybrid_weighted")`. Hybrids are built through the
same factory as the baselines, so tests can inject a fake neural encoder everywhere.

### `src/evaluation/presentation_experiments.py` and `presentation_analysis.py`

The presentation-branch experiments, one subcommand each: `equivalence` (inverted BM25 against rank_bm25),
`ablation` (preprocessing), `bm25-grid` (k1 x b), `fusion` (RRF k, alpha, candidate depth), `latency` (warmup,
repeated passes) and `analysis` (bootstrap intervals, Holm, error analysis, verified demo questions,
presentation illustrations). All tuning steps read only dev judgments. Outputs go to `outputs/presentation/`.
See Chapter 7.

### `src/evaluation/tune_fusion.py`

The original tuner, kept to reproduce `outputs/fusion_tuning_dev.json` with the original settings. Reads the
**dev** report's saved BM25 and Dense top-100 rankings, re-fuses them offline for every candidate
setting (21 α values, 11 RRF constants), evaluates each on dev, picks the best by nDCG@10 and writes
`outputs/fusion_tuning_dev.json`. It refuses any report whose split is not `dev`.

### `src/evaluation/analysis.py`

Pure functions over a saved report: `paired_randomization_test`, `holm_adjust`, `bootstrap_ci`,
`significance_rows` (every model pair),
`overlap_matrix` (mean top-k Jaccard), `query_outcomes` (per-question scores for the explorer filters).

### `src/evaluation/visualizations.py`

Draws eight figures with matplotlib from a report (+ the tuning file): grouped metrics at k=10, nDCG by k,
precision/recall by k, MAP/MRR by k, quality vs latency, initialization time, the agreement heatmap and the dev
fusion sweep. Each figure carries a caption with split, query count and mode, so a smoke run can never be
mistaken for a test result.

### `src/ui/`: the application

| Module | Role |
|---|---|
| `app.py` | `st.set_page_config`, injects CSS, builds the sidebar (brand, navigation radio, model legend, and, unless `FINSEARCH_PUBLIC=1`, the data/report folder inputs), then calls the selected page's `render(data_dir, output_dir)` |
| `resources.py` | Every expensive object is cached: `corpus()`, `retriever(name)`, `report()` with `st.cache_resource` (built once per server, shared across reruns and users, never copied); `significance()`, `overlap()`, `outcomes()`, `tuning()`, `summary()` with `st.cache_data`. Hybrids are built from the cached BM25 and Dense objects, so no index exists twice. The report cache key includes the file's modification time, so a re-run benchmark is picked up automatically. |
| `search_service.py` | `SearchService.search()` times the call and attaches passage text and, for hybrids, the score breakdown. `query_terms`, `highlight` (HTML-escaped, `<mark>` around matched words), `term_overlap`, `agreement` (rank of each passage in each model's list). |
| `report_service.py` | Report → pandas tables: `metrics_table`, `curve_table`, `timing_table`, `full_metrics_table`, `significance_table`, `overlap_table`, `outcomes_table`, `fusion_curves`, `headline`, provenance. Validates required fields. |
| `theme.py` | Palette, CSS, and HTML components: hero, KPI tiles, cards, notes, model headings, result cards, the segmented-control radio, example chips |
| `charts.py` | Altair builders: grouped bars, ranked bars, cutoff lines, heatmap, quality-vs-latency scatter, tuning curve, win/tie/loss bars |
| `views/*.py` | The eight pages, including `presentation.py` (Chapter 8) |

## 4.5 The dense embedding cache in detail

Encoding the corpus is the only expensive step (41 minutes on CPU), so it is cached in
`.cache/embeddings/<key>.npz`. The difficulty with caches is *staleness*: reusing vectors that no longer match
the corpus or the model would silently corrupt results. The cache is therefore **content-addressed**: its file
name is the SHA-256 of an identity record containing

- the corpus fingerprint (every ID and text),
- the model name and the **resolved commit hash** of the checkpoint,
- the encoder's maximum sequence length, the sentence-transformers version,
- the text-construction scheme, the normalisation, and the **device** (cpu / cuda / mps).

If any of these change, the key changes and the corpus is re-encoded. On load, the file's stored identity is
compared again, the matrix shape is checked against the corpus size, values must be finite and rows must have
unit length; any failure triggers a rebuild. Writes go to a temporary file that is atomically renamed, so an
interrupted encoding can never leave a half-written "valid" cache. This is why the device defaults to CPU: the
same cache then works on every laptop.

## 4.6 How the app keeps judgments away from models

| Component | Reads qrels? |
|---|---|
| All retrievers and factories | **Never** |
| Search and Compare pages | **Never** (`load_corpus` only) |
| Evaluator (`metrics.py`, `run_baselines`) | Yes: that is its job |
| Tuning script | Dev qrels only |
| Query explorer | Yes, to *display* the answer key next to rankings that were already saved |
| Dataset page | Yes, to show split statistics and one example |

A test (`test_complete_offline_workflow_no_leakage`) records every argument passed to the model factory and
asserts that only the corpus crosses that boundary, and that changing the qrels does not change any ranking.

## 4.7 Error handling and failure isolation

- **Data errors** stop loading with the file name and line number.
- **One model failing** (e.g. the neural checkpoint cannot be downloaded) is recorded in the report as
  `failed` with the error text; the other models still run and are saved; the CLI exits non-zero.
- **In the app**, each model column catches its own error and shows it in that column only, so a missing
  Dense model never blocks TF-IDF or BM25.
- **Skipped models** (not requested, or `--skip-dense`) appear as `skipped` with the reason and are left out of
  charts instead of being drawn as zero.
