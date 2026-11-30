# FinSearch — Financial Information Retrieval

DS5603 Phase 1: financial question-to-passage retrieval over **BEIR FiQA-2018**, with independent **TF-IDF**, **BM25**, and pretrained **MiniLM dense** baselines. Includes strict dataset validation, exact search, six evaluation metric families, reproducible JSON/CSV reports, presentation figures and a Streamlit demo. No training, fusion, reranking, ANN indexes or answer generation is included.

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

# Full lexical evaluation; dense is explicitly recorded as skipped
python -m src.evaluation.run_baselines --split test --models tfidf bm25 \
  --output-dir outputs/lexical

# All three models, all required cutoffs, full test split and full corpus
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 \
python -m src.evaluation.run_baselines --split test --models tfidf bm25 dense \
  --k-values 1 3 5 10 20 100 --device cpu

# Development smoke run: only five queries, still the FULL document corpus
# Dense initialization still encodes every document on the first run.
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 \
python -m src.evaluation.run_baselines --split dev --max-queries 5 \
  --output-dir outputs/smoke --device cpu

# Six comparison figures, both PNG and SVG
python -m src.evaluation.visualizations --report outputs/baseline_eval.json \
  --output-dir outputs/figures

# Interactive search, side-by-side model comparison, evaluation dashboard and dataset info
python -m streamlit run src/ui/app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`. Models initialize lazily on first search and are cached across reruns; the dense model also reuses its disk embedding cache. The first full CPU encoding can take tens of minutes. For immediate use, select TF-IDF or BM25. Errors loading one model are displayed in its comparison column without preventing the other models from running.

Additional CLI controls: `--split train|dev|test`, `--data-dir PATH` (parent of `fiqa/`), `--output-dir PATH`, `--dense-model ID`, `--dense-revision REVISION`, `--batch-size N`, `--cache-dir PATH`, `--device cpu|cuda|mps`, `--skip-dense`, `--no-download` (dataset only), `--max-queries N`. Configure lexical preprocessing and BM25 defaults in `config.py`; every effective setting is saved in reports. A custom model without `--dense-revision` resolves the checkpoint's revision when available. No fallback checkpoint is substituted silently.

Reports are overwritten when reusing an output directory, so use separate directories for experiments. Smoke reports are explicitly labeled and should never be presented as full test results. Keep configuration choices on the development split; do not tune on test results.

## Actual dataset inspection

The downloaded official archive contains **57,638 documents**, **6,648 queries**, and **17,110 judgments**: train 5,500 queries/14,166 judgments, dev 500/1,238, test 648/1,706. All 57,638 titles are empty; 38 passages are empty and retained. No duplicate IDs or judgments were detected. Average document length is **138.478 lexical tokens**; vocabulary size is **80,426**. See [dataset details](docs/DATASET.md) and `outputs/dataset_summary.json`.

## Validation and measured results

See [execution record](docs/RESULTS.md) for verified tests, benchmark results and limitations. Results tables are populated only from local executions, never from the SciDocs reference project. All six families—Precision, Recall, F1, MRR, MAP and nDCG—are reported at 1, 3, 5, 10, 20 and 100. Initialization and end-to-end query latency are measured separately, including query encoding for dense.

<!-- VERIFIED_RESULTS -->
Full test evaluation of all three baselines: **648 judged test queries** against the complete **57,638-passage** corpus, mode `full-split-full-corpus`. Produced by a single serial run of `src/evaluation/run_baselines.py` on CPU (AMD Ryzen 5 5600H); reports in `outputs/baseline_eval.json` and `outputs/baseline_eval.csv`, figures in `outputs/figures/`.

| Model | Precision@10 | Recall@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.0502 | 0.2118 | 0.0756 | 0.2043 | 0.1172 | 0.1638 |
| BM25 | 0.0619 | 0.2780 | 0.0943 | 0.2703 | 0.1597 | 0.2167 |
| Dense (MiniLM-L6-v2) | **0.1045** | **0.4413** | **0.1564** | **0.4451** | **0.2914** | **0.3687** |

nDCG across every evaluated cutoff:

| Model | nDCG@1 | nDCG@3 | nDCG@5 | nDCG@10 | nDCG@20 | nDCG@100 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.1389 | 0.1370 | 0.1472 | 0.1638 | 0.1823 | 0.2264 |
| BM25 | 0.2022 | 0.1831 | 0.1949 | 0.2167 | 0.2372 | 0.2675 |
| Dense (MiniLM-L6-v2) | 0.3472 | 0.3318 | 0.3450 | 0.3687 | 0.3943 | 0.4393 |

Cost, measured separately from quality:

| Model | Initialization (s) | Mean query (ms) | Median (ms) | p95 (ms) | Total retrieval (s) |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 4.96 | 18.9 | 18.9 | 24.3 | 12.2 |
| BM25 | 5.03 | 257.6 | 233.7 | 464.3 | 166.9 |
| Dense (MiniLM-L6-v2) | 4.50 | 72.4 | 88.3 | 97.8 | 46.9 |

Dense initialization is 4.50 s **only because the embedding cache was already populated** by an earlier run; the first encoding of all 57,638 passages took **41 minutes** of CPU time (`embedding_cache_hit` records which case applies). Dense query latency includes encoding the query, so it is end-to-end and not merely the exact-search time.

Pretrained MiniLM dense retrieval outperforms both lexical baselines on every metric at every cutoff, by roughly 70% relative nDCG@10 over BM25. This is expected on FiQA: questions and answer passages share little vocabulary, which penalises exact term matching. BM25 beats TF-IDF everywhere, consistent with its term-frequency saturation and length normalisation. No result here is copied from the SciDocs reference project.
<!-- END_VERIFIED_RESULTS -->

## Structure

```text
config.py                    Single source of configuration defaults
requirements.txt / .lock     Application and exact environment dependencies
src/
  data_loader.py             Download, corpus-only search loading, split validation
  inspect_dataset.py         Actual statistics and JSON report
  preprocessing.py           Configurable lexical preprocessing
  base_models/               Common interface, TF-IDF, BM25, exact dense + cache
  evaluation/                Metrics, benchmark CLI, serialization, six figures
  ui/                        Search service, report reader, theme, Streamlit pages
tests/                       Offline retrieval, metric, pipeline and UI tests
docs/                        Architecture, dataset, evaluation, results, future work
data/                        Downloaded FiQA archive and files (Git-ignored)
outputs/                     Generated reports and figures (Git-ignored)
.cache/embeddings/           Content/checkpoint-specific dense cache (Git-ignored)
```

The retriever contract is `retrieve(query, k) -> [(document_id, score), ...]`, descending score with ascending original ID tie-breaking. The search service maps those IDs to actual passages. Qrels remain exclusively in offline evaluation. Corpus and query IDs are separate namespaces, even when their string values coincide.

Read [architecture and model formulas](docs/ARCHITECTURE.md), [metric formulas and protocol](docs/EVALUATION.md), and [future phases](docs/FUTURE_WORK.md). A Mermaid diagram and the reference-repository study are in the architecture document. Future query likelihood, LSI/LDA, fusion, learning to rank and RAG can use the common interface; none is implemented in this phase.

Sources: [BEIR](https://github.com/beir-cellar/beir), [FiQA dataset card](https://huggingface.co/datasets/BeIR/fiqa), [architectural reference](https://github.com/Murali47k/DS5603_IR_Project). Dataset passages are historical Q&A and may be wrong or outdated; the demo does not provide verified financial advice.
