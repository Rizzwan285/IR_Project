# FinSearch: Financial Information Retrieval

DS5603 Information Retrieval project: financial question-to-passage retrieval over **BEIR FiQA-2018** (57,638
answer passages, 648 held-out judged test questions). Five methods are compared: **TF-IDF**, **Okapi BM25**,
pretrained **MiniLM dense** retrieval, and two **hybrids** that combine BM25 with Dense (**reciprocal rank
fusion** and **weighted score fusion**). Preprocessing, BM25's k1 and b and the fusion settings were chosen on
the dev split only. The project includes strict dataset validation, exact search, six metric families at six
cutoffs, significance tests and confidence intervals, error analysis, reproducible JSON reports, and a Streamlit
app with score explanations and a built-in **Presentation** page. No model is trained; there is no reranker, ANN
index or answer generation.

**Headline (test split, nDCG@10, final configuration):** Hybrid Weighted **0.401** > Hybrid RRF 0.380 > Dense
0.369 > BM25 0.249 > TF-IDF 0.173. Weighted fusion beats Dense by 0.032 (paired randomization test with Holm
correction, p = 0.001); RRF vs Dense is not significant (p = 0.11). The original settings gave 0.395 / 0.359 /
0.369 / 0.217 / 0.164 and are kept for comparison.

## Quick start (everything is already computed on this machine)

```bash
./run_app.sh            # or: .venv/bin/python -m streamlit run src/ui/app.py
python scripts/check_demo.py   # optional: verify data, saved results, offline model and demo questions
```

Open **http://localhost:8501**. The app has eight pages: Overview, Presentation, Search, Compare models, Query
explorer, Evaluation dashboard, Methods and Dataset information.

- Presenting? Use the **Presentation** page with the speaking script in [docs/script.md](docs/script.md) and the
  checklist in [docs/PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md).
- Learning the project? Start with the [FinSearch Handbook](docs/handbook/README.md): theory, code walkthrough,
  methodology, experiments, app guide, workflows and viva questions.
- Another laptop: [new-laptop setup](docs/NEW_MACHINE_SETUP.md). Sharing online: [deployment](docs/DEPLOYMENT.md).

## Setup

Run from this repository root. Python 3.12 was verified; the code targets Python 3.11 to 3.13. CPU execution is supported. First-time dataset/checkpoint downloads require internet; subsequent runs reuse local files. The dense corpus cache requires approximately 85 MiB; model dependencies and working memory require additional space.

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

An appropriate CUDA PyTorch build can be used on a GPU machine. Model outputs may have small floating-point differences across devices. The final preprocessing (stopwords + Porter stemming) needs no NLTK downloads; the lemmatization rows of the preprocessing ablation need `python -m nltk.downloader wordnet omw-1.4`.

## Run

```bash
# Download, strictly validate, inspect every split, and save actual statistics
python -m src.inspect_dataset

# Offline unit and integration tests: synthetic data, mocked dense encoder
python -m pytest -q

# Dev experiments (write outputs/presentation/*.json); see docs/handbook/07 for what each does
python -m src.evaluation.presentation_experiments equivalence
python -m src.evaluation.presentation_experiments ablation
python -m src.evaluation.presentation_experiments bm25-grid --preprocessing stopwords+stemming
python -m src.evaluation.presentation_experiments fusion --preprocessing stopwords+stemming --k1 1.0 --b 0.5
# The chosen values are frozen in config.py. Then the final runs:
python -m src.evaluation.run_baselines --split dev  --output-dir outputs/presentation/dev
python -m src.evaluation.run_baselines --split test --output-dir outputs/presentation
python -m src.evaluation.presentation_experiments latency
python -m src.evaluation.presentation_experiments analysis
python -m src.evaluation.presentation_figures

# Interactive app
python -m streamlit run src/ui/app.py
```

Models initialize lazily on first search and are cached across reruns; hybrids reuse the cached BM25 and Dense indexes. The dense model reuses its disk embedding cache; the first full CPU encoding of the corpus took 41 minutes. Errors loading one model are displayed in its own column without preventing the other models from running.

Additional CLI controls: `--split train|dev|test`, `--models tfidf bm25 dense hybrid_rrf hybrid_weighted`, `--data-dir PATH` (parent of `fiqa/`), `--output-dir PATH`, `--dense-model ID`, `--dense-revision REVISION`, `--batch-size N`, `--cache-dir PATH`, `--device cpu|cuda|mps`, `--skip-dense` (also skips both hybrids), `--no-download` (dataset only), `--max-queries N`. Lexical preprocessing, BM25 and fusion settings live in `config.py` (with the original values in `ORIGINAL_SETTINGS`); every effective setting is saved in reports.

Reports are overwritten when reusing an output directory, so use separate directories for experiments. Smoke reports are explicitly labeled and should never be presented as full test results. Tuning uses dev only. The original project's test results had been seen before the presentation-branch experiments, so the final test run is reported as a follow-up evaluation.

## Actual dataset inspection

The downloaded official archive contains **57,638 documents**, **6,648 queries**, and **17,110 judgments**: train 5,500 queries/14,166 judgments, dev 500/1,238, test 648/1,706. All 57,638 titles are empty; 38 passages are empty and retained. No duplicate IDs or judgments were detected. Average document length is **138.478 lexical tokens**; vocabulary size is **80,426**. See [dataset details](docs/DATASET.md) and `outputs/dataset_summary.json`.

## Validation and measured results

See the [execution record](docs/RESULTS.md) for verified tests, benchmark results, significance tests and limitations. Every number below comes from a local execution; none is copied from the SciDocs reference project or published BEIR tables.

<!-- VERIFIED_RESULTS -->
Follow-up test evaluation of the final configuration: **648 judged test queries** against the complete
**57,638-passage** corpus, mode `full-split-full-corpus`, CPU (AMD Ryzen 5 5600H). Settings were selected on the
500-query dev split beforehand: stopwords + Porter stemming, k1 = 1.0, b = 0.5, RRF k = 5, alpha = 0.4, 200
candidates per component. Best value per column in bold.

| Model | Precision@10 | Recall@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.0532 | 0.2271 | 0.0803 | 0.2102 | 0.1245 | 0.1732 | 0.4885 |
| BM25 | 0.0685 | 0.3084 | 0.1045 | 0.3094 | 0.1895 | 0.2493 | 0.5478 |
| Dense (MiniLM-L6-v2) | 0.1045 | 0.4413 | 0.1564 | 0.4451 | 0.2914 | 0.3687 | 0.7061 |
| Hybrid RRF (k = 5) | 0.1060 | 0.4581 | 0.1598 | 0.4553 | 0.3005 | 0.3803 | 0.7111 |
| Hybrid Weighted (alpha = 0.4) | **0.1096** | **0.4673** | **0.1642** | **0.4841** | **0.3220** | **0.4008** | **0.7232** |

95% bootstrap intervals for nDCG@10: Weighted 0.374 to 0.428, RRF 0.354 to 0.407, Dense 0.342 to 0.396, BM25
0.225 to 0.274, TF-IDF 0.153 to 0.195. Nine of the ten pairwise differences are significant after Holm
correction; Dense vs RRF is not.

Latency, warmed-up benchmark (3 passes over the 648 test questions, one process, laptop CPU; details
in [Chapter 7.8](docs/handbook/07_experiments_and_results.md)):

| Model | Mean (ms) | Median (ms) | p95 (ms) | Measurements |
|---|---:|---:|---:|---:|
| TF-IDF | 8.3 | 8.0 | 10.7 | 1,944 |
| BM25 (inverted index) | 2.3 | 2.2 | 4.0 | 1,944 |
| Dense (MiniLM) | 19.3 | 18.7 | 22.0 | 1,944 |
| Hybrid RRF | 27.4 | 27.1 | 35.0 | 1,944 |
| Hybrid Weighted | 31.4 | 31.0 | 38.5 | 1,944 |
| BM25 via rank_bm25 (original engine; 100 questions, 1 pass) | 106.0 | 96.5 | 169.6 | 100 |

The inverted-index BM25 gives the same scores as rank_bm25 about 46 times faster. Dense initialization is fast only
because the embedding cache was already populated; the first encoding of all passages took
41 minutes.

Findings:

- **Semantic beats lexical.** Dense outperforms BM25 by 0.119 nDCG@10: FiQA questions and answers often use
  different words. On questions whose relevant passage shares less than half of the question's words, BM25
  scores 0.10 and Dense 0.27.
- **Fusion helps.** Weighted fusion is the best model on every metric at k = 10 and in Recall@100.
- **Dev tuning helped mostly through preprocessing.** Stemming plus stopword removal raised BM25 from 0.228 to
  0.265 on dev; tuning k1 and b added only 0.003. Test BM25 rose from 0.217 to 0.249.
- **Same scores, much faster BM25.** The inverted-index BM25 reproduces rank_bm25's scores bit for bit on all
  1,148 dev and test questions.
- **Errors.** 159 of 648 test questions have no relevant passage in any model's top 10 (174 with the original
  settings); judgments are incomplete, so some of these are unjudged good answers.

## Structure

```text
config.py                    Single source of configuration defaults
requirements.txt / .lock     Application and exact environment dependencies
src/
  data_loader.py             Download, corpus-only search loading, split validation
  inspect_dataset.py         Actual statistics and JSON report
  preprocessing.py           Configurable lexical preprocessing
  base_models/               Common interface, TF-IDF, BM25, exact dense + cache, hybrid fusion
  evaluation/                Metrics, benchmark CLI, dev experiments, significance/CI/error analysis, figures
  ui/                        Search and explanations, report reader, charts, diagrams, theme; views/ holds the eight pages
tests/                       Offline retrieval, metric, pipeline and UI tests
docs/                        Handbook, speaking script, architecture, dataset, evaluation, results, setup, deployment
scripts/                     Artifact bundle (pack/unpack/check) and the pre-presentation check
run_app.sh                   One-command launcher for the Streamlit app
data/                        Downloaded FiQA archive and files (Git-ignored)
outputs/                     Original run (baseline_eval.json) and final results in outputs/presentation/ (Git-ignored)
.cache/embeddings/           Content/checkpoint-specific dense cache (Git-ignored)
```

The retriever contract is `retrieve(query, k) -> [(document_id, score), ...]`, descending score with ascending original ID tie-breaking. The search service maps those IDs to actual passages. Qrels remain exclusively in offline evaluation. Corpus and query IDs are separate namespaces, even when their string values coincide.

Read [architecture and model formulas](docs/ARCHITECTURE.md), [metric formulas and protocol](docs/EVALUATION.md), and [future phases](docs/FUTURE_WORK.md). A Mermaid diagram and the reference-repository study are in the architecture document. Query likelihood, LSI/LDA, learning to rank, cross-encoder reranking and RAG can use the common interface; none is implemented.

Sources: [BEIR](https://github.com/beir-cellar/beir), [FiQA dataset card](https://huggingface.co/datasets/BeIR/fiqa), [architectural reference](https://github.com/Murali47k/DS5603_IR_Project). Dataset passages are historical Q&A and may be wrong or outdated; the demo does not provide verified financial advice.
