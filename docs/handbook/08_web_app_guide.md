# 8. The web application

Start it with `./run_app.sh` (or `python -m streamlit run src/ui/app.py`) and open http://localhost:8501.
Code: `src/ui/app.py` (navigation), `src/ui/views/*.py` (one file per page), `src/ui/theme.py` (style),
`src/ui/charts.py` (Altair charts), `src/ui/diagrams.py` (Graphviz diagrams), `src/ui/provenance.py`
(parameter table), `src/ui/search_service.py` (search and score explanations), `src/ui/report_service.py`
(reading saved results), `src/ui/resources.py` (caching).

## 8.1 Layout and navigation

The left sidebar lists the eight pages and the five models with their colours. Under "Data and report
folders" you can point the app at another dataset or report folder (hidden in public deployments). By default
the app reads the final presentation run in `outputs/presentation/`; if that does not exist it falls back to
the original run in `outputs/`.

Each model keeps one colour everywhere (app, charts, saved figures): TF-IDF blue, BM25 orange, Dense green,
Hybrid RRF purple, Hybrid Weighted pink.

Colour always carries meaning. A navy sidebar with a five-bar logo (one bar per model) frames a white page.
Everything that belongs to one model uses that model's colour: result columns, rank badges, score bars, the
Methods headings, the Query explorer score tiles and Presentation sections 5 to 9. Other Presentation sections
are grouped by colour (indigo background, gold live demo, teal evaluation, plum wrap-up), and the segmented
progress bar shows those groups. Judged-relevant passages are always green. There are no emoji, captions are
short, and details sit behind expanders.

## 8.2 Overview

One screen: what the project does, the headline numbers (computed from the report), the nDCG@10 chart, four
findings generated from the numbers, the architecture diagram and a list of pages.

## 8.3 Presentation

The whole project as 16 sections (Introduction, Dataset, Architecture, Preprocessing, TF-IDF, BM25, Dense,
RRF, Weighted fusion, Comparison and demo, Metrics, Methodology, Results, Error analysis, Course concepts,
Conclusion). Use **Previous** / **Next** or the section selector; a thin bar shows progress.

- Nothing is computed when a section opens: experimental numbers come from the saved JSON files, and small
  teaching examples (marked "illustrative") are computed from a few constructed numbers.
- Section 10 has buttons that open **Compare models** or **Search** with a verified demo question already
  filled in. Those pages then show **Back to the presentation**, which returns to the same section.
- If an experiment file is missing, the section says which command creates it instead of failing.

The matching speaking script is [docs/script.md](../script.md).

## 8.4 Search

Type a question (or click an example), choose one model and the number of results.

- Each result shows rank, passage ID, score, and the passage with query terms highlighted. Highlighting uses
  the same stopword removal and stemming as the lexical models, so a highlighted word is a word BM25 and
  TF-IDF actually matched.
- **Why this result?** expands a breakdown computed from the same retriever objects that ranked the passage:
  - TF-IDF: per term, tf in the passage, IDF, query weight, passage weight and their product. The products add
    up to the cosine score.
  - BM25: per term, times in the query, tf, document frequency, IDF and contribution, with the passage length,
    average length, k1 and b. The contributions add up to the score.
  - Dense: the cosine similarity, with a note that embedding dimensions are not words.
  - Hybrid RRF: each component's rank and its 1/(k + rank) contribution.
  - Hybrid Weighted: each component's raw score, the list minimum and maximum, the normalized score, the
    weight and the contribution, a two-colour bar, and the BM25 terms behind the lexical part.
- If the question is exactly a FiQA dev or test question, the page says so and marks the judged relevant
  passages in green. For any other question there is no answer key, so no accuracy can be shown.
- Scores are not probabilities and are not comparable across models (the caption says so).

## 8.5 Compare models

The same question through several models in columns. Each column shows the latency and, for benchmark
questions, how many judged relevant passages it found. For hybrids, a short line under each result shows the
BM25 and Dense ranks and contributions. Below: the overlap (Jaccard) between each pair's top k and a table of
each passage's rank in each model.

## 8.6 Query explorer

Judged test questions replayed from the saved report, exactly as they were scored, with the relevant passages
in green. Filters: all questions, weighted fusion beats both components, Dense beats BM25, BM25 beats Dense,
hybrid worse than a component, every model misses. The answer key at the bottom shows where each model ranked
each relevant passage in its top 100. This page needs no model, so it is the fallback if models cannot load.

## 8.7 Evaluation dashboard

Seven tabs:

| Tab | Content |
|---|---|
| Results | metrics at a chosen cutoff, grouped bars, 95% bootstrap intervals, original versus final settings |
| Across cutoffs | one metric family at k = 1 to 100 |
| Significance | paired randomization tests with Holm-adjusted p-values, wins/ties/losses chart |
| Tuning (dev) | preprocessing ablation, BM25 k1 x b heatmap, alpha and RRF k curves, candidate depth table |
| Efficiency | warmed-up latency (mean, median, p95), one-time costs, rank_bm25 comparison |
| Error analysis | success / ranking failure / retrieval failure, question types, notable groups, model agreement |
| Provenance | where every setting comes from, run configuration, model cards |

The confidence intervals and error analysis are shown only when `analysis_test.json` was computed from the
report that is open, so they can never describe a different run.

## 8.8 Methods

For each model: what it does, how it decides relevance, what gives a high score and its main limitation, with
the formula and exact settings in an expander. A second tab gives the six metrics; a third gives the parameter
provenance table.

## 8.9 Dataset information

Corpus and question counts, a split bar (train unused, dev for choosing settings, test for reporting), the
per-split judgment table, a real judged example and data quality notes.

## 8.10 Performance and caching

- The corpus and each model's index are built once per app session (`st.cache_resource`). First use: corpus
  a few seconds, TF-IDF and BM25 tens of seconds (stemming the whole corpus once), Dense a few seconds (model
  files plus the cached embeddings). Warm them up before a demo (see [docs/script.md](../script.md)).
- Lexical indexes exist only in memory and are built from `config.py`, so changing preprocessing, k1 or b can
  never reuse an old index: restart the app. The dense embedding cache on disk is keyed by corpus, model,
  revision and device and is rebuilt automatically if any of them changes.
- After warm-up a search takes a few milliseconds (BM25, TF-IDF) to a few tens of milliseconds (Dense,
  hybrids).
- Threads: `src/runtime.py` limits the BLAS library to one thread and PyTorch to four. Without this the two
  thread pools compete on every Dense query; on the project laptop a Dense query took about 90 ms instead of
  about 20 ms. The limits change speed only, not results.
