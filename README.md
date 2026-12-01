# FinSearch — Financial Information Retrieval

DS5603 Information Retrieval project: financial question-to-passage retrieval over **BEIR FiQA-2018** (57,638 answer passages, 648 held-out judged test questions). Three baselines span the IR spectrum — **TF-IDF**, **Okapi BM25** and pretrained **MiniLM dense** retrieval — and two **hybrid** models fuse BM25 with Dense evidence (**reciprocal rank fusion** and **weighted score fusion**, both tuned on the dev split only). Includes strict dataset validation, exact search, six metric families at six cutoffs, paired significance tests, reproducible JSON/CSV reports, presentation figures and an interactive Streamlit app. No model is trained; there is no reranker, ANN index or answer generation.

**Headline (test split, nDCG@10):** Hybrid Weighted **0.3947** > Dense 0.3687 > Hybrid RRF 0.3586 > BM25 0.2167 > TF-IDF 0.1638. Weighted fusion beats Dense by 7.1% relative (paired randomization test, p < 0.001); RRF does not beat Dense (p = 0.19).

## Quick start (everything is already computed on this machine)

```bash
./run_app.sh            # or: .venv/bin/python -m streamlit run src/ui/app.py
```

Open **http://localhost:8501**.

**New to the project or preparing for questions?** Start with the [FinSearch Handbook](docs/handbook/README.md): theory, code walkthrough, methodology, results, app guide, workflows and 70 viva questions. To share it — on your Wi-Fi, with Docker, or as a public Hugging Face Space — see [deployment](docs/DEPLOYMENT.md) (`docker build -t finsearch . && docker run -p 8501:8501 finsearch`). The app has seven pages: Overview · Search · Compare models · Query explorer · Evaluation dashboard · Methods · Dataset information. See the [presentation guide](docs/PRESENTATION_GUIDE.md) for a demo script, talking points and likely questions, [new-laptop setup](docs/NEW_MACHINE_SETUP.md) to run it on another machine after cloning, and [deployment](docs/DEPLOYMENT.md) to publish the app on Hugging Face Spaces.

## Setup

Run from this repository root. Python 3.12 was verified; the code targets Python 3.11–3.13. CPU execution is supported. First-time dataset/checkpoint downloads require internet; subsequent runs reuse local files. The dense corpus cache requires approximately 85 MiB; model dependencies and working memory require additional space.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install CPU PyTorch first to avoid downloading CUDA dependencies:
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

`requirements.txt` pins the application libraries; `requirements.lock` records all installed versions from the verified Linux/Python 3.12 environment. To reproduce that exact CPU environment instead of the two installation commands above:

```bash
python -m pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu
```

An appropriate CUDA PyTorch build can be used on a GPU machine. Model outputs may have small floating-point differences across devices. Default preprocessing needs no NLTK downloads. Optional noun lemmatization requires `python -m nltk.downloader wordnet`.

## Run

```bash
# Download, strictly validate, inspect every split, and save actual statistics
python -m src.inspect_dataset

# Offline unit and integration tests: synthetic data, mocked dense encoder
python -m pytest -q

# 1) DEV split: baseline rankings used to choose the fusion settings
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 \
python -m src.evaluation.run_baselines --split dev --models tfidf bm25 dense --device cpu --output-dir outputs/dev

# 2) Sweep RRF k and the BM25 weight alpha on dev; writes outputs/fusion_tuning_dev.json.
#    Copy the chosen values into config.py (rrf_k, hybrid_alpha) BEFORE touching test.
python -m src.evaluation.tune_fusion

# 3) TEST split: all five models, all cutoffs, full corpus (about 8 minutes on CPU with cached embeddings)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 \
python -m src.evaluation.run_baselines --split test --k-values 1 3 5 10 20 100 --device cpu

# Lexical-only run (dense and both hybrids are recorded as skipped)
python -m src.evaluation.run_baselines --split test --models tfidf bm25 --output-dir outputs/lexical

# Development smoke run: only five queries, still the FULL document corpus
python -m src.evaluation.run_baselines --split dev --max-queries 5 --output-dir outputs/smoke --device cpu

# Eight comparison figures (PNG + SVG), including the agreement heatmap and the dev fusion sweep
python -m src.evaluation.visualizations --report outputs/baseline_eval.json --output-dir outputs/figures

# Interactive app
python -m streamlit run src/ui/app.py
```

Models initialize lazily on first search and are cached across reruns; hybrids reuse the cached BM25 and Dense indexes. The dense model reuses its disk embedding cache — the first full CPU encoding of the corpus took 41 minutes. Errors loading one model are displayed in its own column without preventing the other models from running.

Additional CLI controls: `--split train|dev|test`, `--models tfidf bm25 dense hybrid_rrf hybrid_weighted`, `--data-dir PATH` (parent of `fiqa/`), `--output-dir PATH`, `--dense-model ID`, `--dense-revision REVISION`, `--batch-size N`, `--cache-dir PATH`, `--device cpu|cuda|mps`, `--skip-dense` (also skips both hybrids), `--no-download` (dataset only), `--max-queries N`. Configure lexical preprocessing, BM25 and fusion defaults in `config.py`; every effective setting is saved in reports.

Reports are overwritten when reusing an output directory, so use separate directories for experiments. Smoke reports are explicitly labeled and should never be presented as full test results. Tuning uses dev only; test results are reported once with frozen settings.

## Actual dataset inspection

The downloaded official archive contains **57,638 documents**, **6,648 queries**, and **17,110 judgments**: train 5,500 queries/14,166 judgments, dev 500/1,238, test 648/1,706. All 57,638 titles are empty; 38 passages are empty and retained. No duplicate IDs or judgments were detected. Average document length is **138.478 lexical tokens**; vocabulary size is **80,426**. See [dataset details](docs/DATASET.md) and `outputs/dataset_summary.json`.

## Validation and measured results

See the [execution record](docs/RESULTS.md) for verified tests, benchmark results, significance tests and limitations. Every number below comes from a local execution; none is copied from the SciDocs reference project or published BEIR tables.

<!-- VERIFIED_RESULTS -->
Full test evaluation: **648 judged test queries** against the complete **57,638-passage** corpus, mode `full-split-full-corpus`, one serial run of `src/evaluation/run_baselines.py` on CPU (AMD Ryzen 5 5600H). Fusion settings were selected on the 500-query dev split beforehand. Best value per column in bold.

| Model | Precision@10 | Recall@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.0502 | 0.2118 | 0.0756 | 0.2043 | 0.1172 | 0.1638 |
| BM25 | 0.0619 | 0.2780 | 0.0943 | 0.2703 | 0.1597 | 0.2167 |
| Dense (MiniLM-L6-v2) | 0.1045 | 0.4413 | 0.1564 | 0.4451 | 0.2914 | 0.3687 |
| Hybrid RRF (k = 5) | 0.1025 | 0.4438 | 0.1543 | 0.4260 | 0.2782 | 0.3586 |
| Hybrid Weighted (α = 0.3) | **0.1113** | **0.4684** | **0.1660** | **0.4741** | **0.3147** | **0.3947** |

nDCG across every evaluated cutoff:

| Model | nDCG@1 | nDCG@3 | nDCG@5 | nDCG@10 | nDCG@20 | nDCG@100 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.1389 | 0.1370 | 0.1472 | 0.1638 | 0.1823 | 0.2264 | 0.4632 |
| BM25 | 0.2022 | 0.1831 | 0.1949 | 0.2167 | 0.2372 | 0.2675 | 0.4737 |
| Dense (MiniLM-L6-v2) | 0.3472 | 0.3318 | 0.3450 | 0.3687 | 0.3943 | 0.4393 | **0.7061** |
| Hybrid RRF (k = 5) | 0.3179 | 0.3161 | 0.3296 | 0.3586 | 0.3854 | 0.4260 | 0.6925 |
| Hybrid Weighted (α = 0.3) | **0.3827** | **0.3512** | **0.3680** | **0.3947** | **0.4199** | **0.4577** | 0.7025 |

Cost, measured separately from quality:

| Model | Initialization (s) | Mean query (ms) | Median (ms) | p95 (ms) | Total retrieval (s) | Cached embeddings |
|---|---:|---:|---:|---:|---:|---|
| TF-IDF | 3.28 | 14.5 | 14.7 | 17.2 | 9.4 | n/a |
| BM25 | 3.35 | 216.2 | 207.1 | 369.2 | 140.1 | n/a |
| Dense (MiniLM-L6-v2) | 4.64 | 17.0 | 16.5 | 19.7 | 11.0 | yes |
| Hybrid RRF (k = 5) | 4.56 | 235.3 | 226.7 | 387.7 | 152.5 | yes |
| Hybrid Weighted (α = 0.3) | 4.48 | 235.7 | 227.0 | 392.2 | 152.7 | yes |

Findings:

- **Semantic beats lexical.** Dense outperforms BM25 by 70% relative nDCG@10 (p < 0.001): FiQA questions and answer passages share little vocabulary, which penalises exact term matching. BM25 beats TF-IDF everywhere (p < 0.001), consistent with term-frequency saturation and length normalisation.
- **Weighted fusion is the best model.** A 30% BM25 / 70% Dense mix of min-max normalised scores improves on Dense in nDCG at every cutoff from 1 to 100 — by 7.1% at nDCG@10 (p < 0.001; better on 150 queries, worse on 110, tied on 388). Dense keeps a slightly higher Recall@100 (0.7061 vs 0.7025). Lexical and dense top-10 lists overlap little (mean Jaccard ≈ 0.1), so they carry complementary evidence.
- **Equal-vote fusion does not help.** RRF treats the much weaker BM25 ranking as an equal partner; even with its constant tuned on dev (k = 5; the textbook k = 60 is worse), it does not beat Dense (−2.8%, p = 0.19, not significant).
- **Cost.** Dense is nearly as fast as TF-IDF per query once its embeddings are cached; BM25 (rank_bm25 scores the full corpus in Python) dominates hybrid latency. Dense initialization is fast **only because the embedding cache was already populated**; the first encoding of all passages took 41 minutes.

## Structure

```text
config.py                    Single source of configuration defaults
requirements.txt / .lock     Application and exact environment dependencies
src/
  data_loader.py             Download, corpus-only search loading, split validation
  inspect_dataset.py         Actual statistics and JSON report
  preprocessing.py           Configurable lexical preprocessing
  base_models/               Common interface, TF-IDF, BM25, exact dense + cache, hybrid fusion
  evaluation/                Metrics, benchmark CLI, dev-split fusion tuning, significance/overlap analysis, figures
  ui/                        Search service, report reader, charts, theme; views/ holds the seven Streamlit pages
tests/                       Offline retrieval, metric, pipeline and UI tests
docs/                        Architecture, dataset, evaluation, results, future work, presentation guide
run_app.sh                   One-command launcher for the Streamlit app
data/                        Downloaded FiQA archive and files (Git-ignored)
outputs/                     Generated reports and figures (Git-ignored)
.cache/embeddings/           Content/checkpoint-specific dense cache (Git-ignored)
```

The retriever contract is `retrieve(query, k) -> [(document_id, score), ...]`, descending score with ascending original ID tie-breaking. The search service maps those IDs to actual passages. Qrels remain exclusively in offline evaluation. Corpus and query IDs are separate namespaces, even when their string values coincide.

Read [architecture and model formulas](docs/ARCHITECTURE.md), [metric formulas and protocol](docs/EVALUATION.md), and [future phases](docs/FUTURE_WORK.md). A Mermaid diagram and the reference-repository study are in the architecture document. Query likelihood, LSI/LDA, learning to rank, cross-encoder reranking and RAG can use the common interface; none is implemented.

Sources: [BEIR](https://github.com/beir-cellar/beir), [FiQA dataset card](https://huggingface.co/datasets/BeIR/fiqa), [architectural reference](https://github.com/Murali47k/DS5603_IR_Project). Dataset passages are historical Q&A and may be wrong or outdated; the demo does not provide verified financial advice.
