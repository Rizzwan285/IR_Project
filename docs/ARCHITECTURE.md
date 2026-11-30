# Architecture

FinSearch solves ad hoc passage retrieval: given a financial question, rank answer passages from the BEIR FiQA corpus. Retrieval produces document IDs and scores, not generated answers. This standalone implementation uses a shared corpus and three independent baseline models.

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
    T --> R[Independent ranked lists]
    M --> R
    D --> R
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
- `src/base_models/`: the retriever contract, shared text extraction and three concrete models. Factories receive only the corpus and settings.
- `src/evaluation/`: model construction timing, serial query execution, metric calculation, failure records, serialization and figures.
- `src/ui/search_service.py`: attaches actual title/text to ranked results, outside Streamlit, and times the call. `app.py` caches the corpus and each model using `st.cache_resource`.
- `src/ui/report_service.py`: Streamlit-independent reading of saved benchmark reports. Page code never parses report JSON, so every dashboard table is unit-tested offline. Required report fields are validated on load, and models whose status is `failed` or `skipped` are excluded from tables and charts and surfaced with their recorded reason rather than being shown as a zero score.
- `src/ui/theme.py`: CSS and presentation helpers only. Its model colours match `src/evaluation/visualizations.py`, so the interface and the saved figures agree.
- `src/ui/app.py`: page layout and rendering. Four pages — search, side-by-side comparison, evaluation dashboard and dataset information — share the cached resources above. A model that fails to initialize is reported in its own column without blocking the others, and interactive results carry an explicit note that a score is not an accuracy measurement.

Retrievers return `list[tuple[str, float]]`, ordered by decreasing score and then ascending string document ID (lexicographic, not numeric). IDs are sorted once at construction; stable score sorting preserves the tie policy. Empty/whitespace queries return no hits. Lexical queries with no vocabulary overlap also return no hits; valid queries can return zero-score tail documents. Positive integer `k` is required, excluding booleans. At most corpus-size hits are returned. No model holds a second full copy of the corpus.

## Baselines

**TF-IDF:** scikit-learn applies smoothed IDF, `idf(t) = log((1 + N)/(1 + df(t))) + 1`, multiplied by raw term frequency. L2-normalized document and query vectors are compared by dot product (cosine). The float32 CSR document matrix is fitted once. Only the per-query score vector becomes dense.

**BM25:** `rank_bm25.BM25Okapi` scores each query term using

`idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))`.

Default `k1=1.5` controls term-frequency saturation; `b=0.75` controls document-length normalization. This library computes `log((N - df + 0.5)/(df + 0.5))` and replaces negative IDF with `epsilon * average_idf` (`epsilon=0.25`). This is the library's variant, not Lucene BM25; frequent-term behavior can differ, especially on tiny corpora. Corpus token frequencies and lengths are prepared once.

**Dense:** pretrained `sentence-transformers/all-MiniLM-L6-v2` at the pinned revision in `config.py`. Both document and query vectors are L2-normalized float32 arrays. Exhaustive dot products compute exact cosine scores for all documents, one query at a time. The checkpoint truncates long input according to its configured maximum sequence length; there is no passage splitting or fine-tuning. Encoding is batched, and the embedding matrix is allocated once. A 57,638 × 384 float32 matrix occupies about 84.4 MiB, excluding model weights and other working memory.

The cache key hashes the ordered IDs and extracted text plus checkpoint identity, resolved revision, encoder identity, maximum sequence length, library version, normalization and device. Writes use atomic replacement; invalid caches are rebuilt. Injected test encoders need an explicit `cache_identity` to cache on disk. Changing an injected encoder requires changing that identity. The query encoder remains loaded even with a cached corpus. CPU works; SentenceTransformer selects an available device unless explicitly set.

## Reference study

Inspected [Murali47k/DS5603_IR_Project](https://github.com/Murali47k/DS5603_IR_Project) at commit `5f5f952b68e7de929c4ad35a0d37af091a66d336` via a local clone. The web viewer timed out; the source clone was accessible. Read the loader, base-model modules, evaluation pipeline, configuration files, requirements, main/module READMEs and baseline/evaluation/UI tests, and examined UI service, settings, metadata and app architecture. The reference project itself was not executed.

Its useful organization is loader → common retriever interface → benchmark/service → UI. Its SciDocs-specific assumptions do not carry over: test-only splitting, paper/citation metadata, citation-derived ranking, hybrid UI and identical query/document ID filtering. FinSearch uses all FiQA splits, does not derive features from qrels, has no paper metadata or fusion, and retains all legitimate retrieved IDs. The reference exposes four standard metrics; FinSearch additionally implements F1 and truncated MRR, with per-query and macro reporting. Its in-memory dense baseline was used as an architectural reference; FinSearch adds batched float32 encoding and validated persistent cache reuse.

No reference benchmark scores are used. No optimization modules were imported or copied.
