# 10. Testing and reproducibility

## 10.1 The test suite at a glance

`python -m pytest -q` → **about 130 tests, about 12 seconds, fully offline.** No dataset download, no neural-model
download: the tests use a 4-passage synthetic corpus (`tests/conftest.py`) and a **mock encoder** that turns
text into tiny vectors by counting the words *bond* and *stock*. This makes the tests fast and deterministic
while still exercising the real code paths (caching, sorting, fusion, evaluation, the actual Streamlit pages).

| File | Tests | What it guarantees |
|---|---:|---|
| `test_data_loader.py` | 7 (+ parametrised cases) | Splits load correctly; malformed JSON, duplicate IDs, unknown references, non-binary labels, non-string titles are rejected with errors; null titles and empty passages are kept; `download=False` never touches the network |
| `test_preprocessing.py` | 2 | Default tokenization and options; lemmatization fails with a helpful message when WordNet is missing |
| `test_retrievers.py` | 7 (+ parametrised) | **Every baseline** obeys the contract: correct top result, unique IDs, sorted by (−score, ID), identical results on repeat calls, empty query → `[]`, invalid k rejected; unknown words and empty corpora handled; TF-IDF stays sparse and is never refitted; ties break by ID; the dense cache is reused when identical, **invalidated** when the corpus/model changes, and **rebuilt** when corrupted |
| `test_hybrid.py` | 9 (+ parametrised) | RRF and weighted fusion match **hand calculations**; min-max edge cases; zero-score lexical hits are not candidates; ties by ID; invalid settings rejected; both hybrids obey the contract; `explain()` matches `retrieve()` and its contributions **add up** to the fused score |
| `test_metrics.py` | 5 (+ parametrised) | Hand-calculated P, R, F1, MRR, MAP, nDCG (Chapter 6 §6.4); macro-averaging; excluded questions; identical query/doc IDs not filtered; tie order respected by trec_eval; invalid qrels, duplicates, unsorted rankings and bad cutoffs rejected |
| `test_evaluation.py` | 3 | Complete offline workflow with all five models: **no label leakage** (only the corpus reaches the factory; changing qrels changes no ranking), report + CSV + 14 figure files written; failure and skip records (a failing Dense fails its hybrid without affecting TF-IDF); `--skip-dense` never constructs Dense |
| `test_analysis.py` | 5 | Randomization test (identical → p = 1, clear difference → p < 0.001, deterministic seed); wins/ties/losses; overlap matrix by hand; headline gains; **tuning runs on dev and refuses a test report** |
| `test_report_service.py` | 13 (+ parametrised) | Dashboard data layer: invalid reports rejected; only successful models reach tables (failed/skipped are never shown as zero); tables have the right shape and values; provenance exposed |
| `test_search_service.py` | 4 | Live search wrapper; hybrid breakdown; **HTML escaping** of passages (no `<script>` injection), highlighting only content words, `$` neutralised; agreement ordering |
| `test_bm25_engine.py` | 9 (+ parametrised) | The inverted-index BM25 gives **bit-identical** scores and rankings to `rank_bm25` for several k1/b/epsilon settings and repeated query terms; b = 1 gives 0 instead of NaN for empty passages; `set_parameters` equals a fresh index; term contributions add up; the epsilon IDF floor; empty, punctuation-only, unknown, very long, numeric and abbreviation queries; invalid settings rejected |
| `test_presentation_support.py` | 8 | Holm and bootstrap by hand; TF-IDF and weighted-fusion explanations add up to the scores; preprocessing stages; documents and queries share preprocessing; the provenance table follows `config.py`; `config.py` equals the saved dev selection when the experiment files are present |
| `test_ui.py` | 6 | The **real Streamlit app** driven by Streamlit's `AppTest`: search with one model, cache reuse (a model is built once), empty question refused, **editing the question re-runs the search and the results name the new question** (regression test for the stale-results bug), hybrid reuses cached components, comparison and agreement table, Overview/Methods/Dataset pages, dashboard before and after a report exists, Query explorer with the answer key, smoke runs flagged, "Why this result?" panels for TF-IDF, BM25 and Weighted, judged-question markers, all 16 Presentation sections without experiment files, and a demo button that opens Compare models and returns to the same section |

## 10.2 How the offline trick works

- **Mock encoder** (`tests/conftest.py`): `encode(texts)` returns `[count("bond"), count("stock"), 0.1]` per text.
  The real `DenseRetriever` code (normalisation, scoring, caching, sorting) runs unchanged.
- **Injected factories:** tests replace `build_retriever` with a function that returns `DenseRetriever(docs,
  encoder=mock)` for `dense` and the real classes otherwise. Because hybrids are built through the same
  factory, they use the mock too.
- **Synthetic dataset folder:** a fixture writes a tiny `fiqa/` (corpus, queries, train/dev/test qrels) into a
  temporary directory, so the loader, the CLI-level functions and the app read real files.

## 10.3 Reproducibility guarantees

| Mechanism | What it protects against |
|---|---|
| `requirements.txt` pins every application library; `requirements.lock` pins the entire verified environment | "Works on my machine" version drift |
| Pinned model revision `c9745ed1…` | The checkpoint silently changing on the Hugging Face Hub |
| SHA-256 of corpus, queries and qrels in every report | Comparing results computed on different data |
| Content-addressed, validated, atomically written embedding cache (Chapter 4 §4.5) | Reusing stale or half-written vectors |
| Device defaults to CPU (`FINSEARCH_DEVICE` to override) | A Mac/GPU laptop silently re-encoding or producing a different cache |
| Deterministic tie-breaking (score desc, ID asc) everywhere, enforced by tests | Rankings changing between runs or machines |
| Fixed random seed in the significance test | p-values changing between runs |
| Environment record (Python, OS, CPU, packages, threads) in every report | Not knowing how a number was produced |
| Smoke runs labelled in the report, figures and dashboard | Presenting a 5-question run as a result |
| Every setting serialized into the report | Not knowing which configuration produced a number |

### Verified reproduction

Presentation branch:

- The inverted-index BM25 gives bit-identical score vectors to `rank_bm25` on all 1,148 dev and test questions
  (`outputs/presentation/bm25_equivalence.json`).
- The preprocessing ablation at the original settings reproduces the original dev numbers exactly (TF-IDF
  0.1783, BM25 0.2284), and the live hybrid RRF on dev (0.4015) equals the offline tuning value.
- For every demo question, the live app returns the same top 10 as the saved final test
  rankings (TF-IDF, BM25 and RRF scores identical; Dense and Weighted scores within 1e-6, float32 rounding from
  the thread settings), and every score explanation adds up to the displayed score.
- All Presentation sections and app pages were rendered with Streamlit's `AppTest` against the real artifacts:
  no exceptions and no error messages.

Original project:

- Re-running the full evaluation reproduced the earlier run: TF-IDF and BM25 rankings **identical**; Dense
  metrics **identical**, with 2 of 648 questions swapping two near-tied passages lower in the top 100 because
  of float32 rounding (largest score difference 2.4 × 10⁻⁷).
- Re-fusing the saved test rankings offline reproduced both live hybrids exactly (0 / 648 mismatches).
- A clean copy of the repository with a fresh virtual environment and the artifact bundle passed all tests (97 at the time),
  reused the shipped embedding cache, and served the app.
- The Docker image (Hugging Face configuration) served all seven pages of the original version with 1.15 GB of memory and reused the
  cache.
- The app was checked in a real browser (Chrome, operating system in dark mode): no exceptions, no console
  errors, on every page and dashboard tab.

## 10.4 Known sources of variation

- **Latency** depends on CPU load and thread settings. Without thread limits, PyTorch and OpenBLAS compete
  for cores and a Dense query took about 90 ms instead of about 20 ms; `src/runtime.py` now sets the limits in
  the app, the benchmark and the experiments. Compare models within one run.
- **Dense scores** can differ in the last float32 digit across CPUs or BLAS libraries; metrics are unaffected in
  practice.
- **Different library versions** (especially sentence-transformers) change the cache key, so the corpus would be
  re-encoded; results should be nearly identical but are not guaranteed bit-for-bit.
