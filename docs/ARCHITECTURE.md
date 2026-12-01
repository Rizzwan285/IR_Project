# Architecture

FinSearch solves ad hoc passage retrieval: given a financial question, rank answer passages from the BEIR FiQA corpus. Retrieval produces document IDs and scores, not generated answers. All models share one corpus: three independent baselines and two hybrids that fuse the BM25 and Dense rankings.

```mermaid
flowchart TD
    A[Official BEIR FiQA archive] --> B[Validated JSONL / TSV loader]
    B --> C[Corpus: original IDs, title and text]
    B --> Q[Split query texts]
    B --> J[Binary qrels]
    C --> T[Sparse TF-IDF index]
    C --> M[BM25 corpus statistics]
    C --> D[Pretrained encoder and embedding cache]
    U[User question] --> S[Search service]
    S --> T
    S --> M
    S --> D
    T --> R[Ranked lists]
    M --> R
    D --> R
    M --> F[Hybrid fusion: RRF / weighted min-max]
    D --> F
    F --> R
    DEV[Dev-split sweep] -.->|frozen rrf_k, alpha| F
    R --> UI[Streamlit search and comparison]
    Q --> E[Benchmark query runner]
    E --> T
    E --> M
    E --> D
    R --> V[Offline metric evaluator]
    J --> V
    V --> O[JSON / CSV reports and figures]
    O --> UI
```

## Boundaries

- `config.py`: frozen settings and preprocessing configuration, the only source of defaults. CLI changes are recorded in each report.
- `src/data_loader.py`: BEIR download utility, strict raw-file validation, split selection. Explicit parsing is used instead of `GenericDataLoader` to detect duplicate IDs before dictionary insertion and normalize missing titles. `load_corpus` is the UI path and never reads qrels.
- `src/preprocessing.py`: configurable lexical tokenization, case normalization, stopwords, stemming or noun lemmatization. Dense inputs retain natural language.
- `src/base_models/`: the retriever contract, shared text extraction, three concrete models and `HybridRetriever` (late fusion of two already-built retrievers). Factories receive only the corpus and settings.
- `src/evaluation/`: model construction timing, serial query execution, metric calculation, failure records, serialization and figures. `presentation_experiments.py` runs the dev experiments (preprocessing ablation, BM25 k1 x b grid, fusion settings and candidate depth), the BM25 equivalence check and the latency benchmark; `presentation_analysis.py` adds bootstrap intervals, Holm correction, error analysis and verified demo questions; `tune_fusion.py` (the original tuner) sweeps fusion settings on saved **dev** rankings (it refuses any other split); `analysis.py` computes paired randomization tests, wins/ties/losses and top-k overlap from a saved report.
- `src/ui/search_service.py`: attaches actual title/text to ranked results, outside Streamlit, times the call, attaches the hybrid score breakdown, and provides escaped query-term highlighting and cross-model agreement. `src/ui/resources.py` caches the corpus, each model and the report with `st.cache_resource`; hybrids reuse the cached BM25 and Dense objects rather than building second copies.
- `src/ui/report_service.py`: Streamlit-independent reading of saved benchmark reports. Page code never parses report JSON, so every dashboard table is unit-tested offline. Required report fields are validated on load, and models whose status is `failed` or `skipped` are excluded from tables and charts and surfaced with their recorded reason rather than being shown as a zero score.
- `src/ui/theme.py` and `src/ui/charts.py`: CSS, HTML components and Altair chart builders only. One fixed light theme (`.streamlit/config.toml`, `base = "light"`), so custom colours never depend on the operating system's dark-mode setting; the sidebar is navy (`[theme.sidebar]`). Colour carries meaning: model colours for anything about one model, and brand colours for page and Presentation section groups. Model colours are a validated, colour-blind-checked categorical palette shared with `src/evaluation/visualizations.py`, so the interface and the saved figures agree.
- `src/ui/app.py` routes between eight pages in `src/ui/views/`: Overview (project story and computed headline results), Presentation (16 sections from saved results, with demo buttons), Search (with a "Why this result?" score breakdown for every model), Compare models (side-by-side plus agreement), Query explorer (saved benchmark rankings next to the answer key), Evaluation dashboard (quality, cutoffs, significance, agreement, efficiency, dev fusion tuning, provenance), Methods (formulas and settings) and Dataset information. A model that fails to initialize is reported in its own column without blocking the others, and interactive results carry an explicit note that a score is not an accuracy measurement. The Query explorer is the only page that reads qrels, and only to display the answer key next to rankings that were already saved.

Retrievers return `list[tuple[str, float]]`, ordered by decreasing score and then ascending string document ID (lexicographic, not numeric). IDs are sorted once at construction; stable score sorting preserves the tie policy. Empty/whitespace queries return no hits. Lexical queries with no vocabulary overlap also return no hits; valid queries can return zero-score tail documents. Positive integer `k` is required, excluding booleans. At most corpus-size hits are returned. No model holds a second full copy of the corpus.

## Baselines

**TF-IDF:** scikit-learn applies smoothed IDF, `idf(t) = log((1 + N)/(1 + df(t))) + 1`, multiplied by raw term frequency. L2-normalized document and query vectors are compared by dot product (cosine). The float32 CSR document matrix is fitted once. Only the per-query score vector becomes dense.

**BM25:** the formula and IDF floor of `rank_bm25.BM25Okapi`, computed with an inverted index (`InvertedBM25`) that visits only the postings of each query term; scores are bit-identical to `rank_bm25` on every dev and test question. Each query term contributes

`idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))`.

`k1` (final 1.0, chosen on dev; the original used the library default 1.5) controls term-frequency saturation; `b` (final 0.5; original 0.75) controls document-length normalization. TF-IDF and BM25 use stopword removal and Porter stemming, chosen by a dev ablation. This library computes `log((N - df + 0.5)/(df + 0.5))` and replaces negative IDF with `epsilon * average_idf` (`epsilon=0.25`). This is the library's variant, not Lucene BM25; frequent-term behavior can differ, especially on tiny corpora. Corpus token frequencies and lengths are prepared once.

**Dense:** pretrained `sentence-transformers/all-MiniLM-L6-v2` at the pinned revision in `config.py`. Both document and query vectors are L2-normalized float32 arrays. Exhaustive dot products compute exact cosine scores for all documents, one query at a time. The checkpoint truncates long input according to its configured maximum sequence length; there is no passage splitting or fine-tuning. Encoding is batched, and the embedding matrix is allocated once. A 57,638 × 384 float32 matrix occupies about 84.4 MiB, excluding model weights and other working memory.

The cache key hashes the ordered IDs and extracted text plus checkpoint identity, resolved revision, encoder identity, maximum sequence length, library version, normalization and device. Writes use atomic replacement; invalid caches are rebuilt. Injected test encoders need an explicit `cache_identity` to cache on disk. Changing an injected encoder requires changing that identity. The query encoder remains loaded even with a cached corpus. CPU works; SentenceTransformer selects an available device unless explicitly set.

## Hybrids

Each component retrieves its top `fusion_candidate_k = 200` passages (chosen on dev from 20, 50, 100, 200; originally 100); BM25 hits with a non-positive score share no weighted query term and are not candidates.

**Reciprocal rank fusion:** `RRF(d) = Σ_r 1 / (k + rank_r(d))` over the lists containing `d`; only ranks are used. `k = 5` was the best of 1 to 200 on dev (the textbook 60 scored lower).

**Weighted score fusion:** each list is min-max normalised per query to [0, 1] (a constant list maps to 1), then `score(d) = α · BM25_norm(d) + (1 − α) · Dense_norm(d)`, with a missing document contributing 0 from that list. `α = 0.4` was the best of 0 to 1 in steps of 0.05 on dev (0.3 in the original version).

Ties are broken by ascending document ID, matching the shared contract. `HybridRetriever.explain()` returns each fused hit's component ranks, raw and normalized scores, list minimum and maximum, and contributions, which the Search page shows on every hybrid result card. The tuner and the live retriever call the same `fuse()` function; re-fusing the saved test rankings offline reproduces the live hybrid rankings exactly.

## Reference study

Inspected [Murali47k/DS5603_IR_Project](https://github.com/Murali47k/DS5603_IR_Project) at commit `5f5f952b68e7de929c4ad35a0d37af091a66d336` via a local clone. The web viewer timed out; the source clone was accessible. Read the loader, base-model modules, evaluation pipeline, configuration files, requirements, main/module READMEs and baseline/evaluation/UI tests, and examined UI service, settings, metadata and app architecture. The reference project itself was not executed.

Its useful organization is loader → common retriever interface → benchmark/service → UI. Its SciDocs-specific assumptions do not carry over: test-only splitting, paper/citation metadata, citation-derived ranking, hybrid UI and identical query/document ID filtering. FinSearch uses all FiQA splits, does not derive features from qrels, has no paper metadata, tunes its fusion on dev rather than test, and retains all legitimate retrieved IDs. The reference exposes four standard metrics; FinSearch additionally implements F1 and truncated MRR, with per-query and macro reporting. Its in-memory dense baseline was used as an architectural reference; FinSearch adds batched float32 encoding and validated persistent cache reuse.

No reference benchmark scores are used. No optimization modules were imported or copied.
