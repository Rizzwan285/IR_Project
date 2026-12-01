# 1. Project overview

## 1.1 The project in one paragraph

**FinSearch** is a search engine for personal-finance questions, built for the DS5603 Information Retrieval
course. A user types a question such as *"Should I pay off my mortgage early or invest the money?"*, and the
system ranks 57,638 answer passages written on community finance Q&A forums, putting the most useful
answers first. We built five ranking methods, **TF-IDF**, **BM25**, **Dense (neural) retrieval** and two
**hybrids** that combine BM25 with Dense. We measured how well each one finds the passages that human
annotators marked as correct, on 648 held-out test questions. Preprocessing, BM25's k1 and b and the fusion
settings were chosen on the 500 dev questions. The best method, **Hybrid Weighted**, scores
**nDCG@10 = 0.401**, 61% better than BM25 and a statistically significant 8.7% better than Dense alone.
Everything is wrapped in a Streamlit web app for search with score explanations, comparison, analysis and a
built-in Presentation page.

## 1.2 The problem we are solving

This is **ad-hoc passage retrieval**:

- **Ad-hoc**: the questions are arbitrary and not known in advance (unlike a fixed set of FAQ buttons).
- **Passage retrieval**: the output is a *ranked list of existing passages*, not a generated answer. We find
  the best answers that already exist; we do not write new ones.

Formally: given a collection *C* of passages and a question *q*, return the *k* passages from *C* that are
most likely to answer *q*, in order of decreasing likelihood.

### Why finance questions are hard

The core difficulty is the **vocabulary mismatch** between questions and answers:

| A user asks | A good answer says |
|---|---|
| "Is it smart to clear my **home loan** early?" | "Many **mortgages** penalize early payment…" |
| "What happens to my 401k when I **change jobs**?" | "I chose to **rollover** my 401k from the previous employer…" |

Questions are short (11 words on average) and conversational. Answers are long (138 words on average),
informal forum posts that often use different words for the same idea. A method that only matches exact
words will miss many good answers. This is the central theme of the whole project: **matching words vs.
matching meaning**, and whether combining them helps.

## 1.3 Goals

1. **Build** three baselines that span the history of IR:
   - TF-IDF: the classic vector-space model (1970s).
   - BM25: the probabilistic model that is still the industry baseline (1990s).
   - Dense retrieval: a modern neural sentence encoder (2019+).
2. **Improve** on the best baseline by fusing lexical (BM25) and semantic (Dense) evidence, two fusion
   methods, Reciprocal Rank Fusion and weighted score fusion.
3. **Evaluate** rigorously: six standard metric families at six cutoffs, settings chosen on a development
   split only, final numbers on a held-out test split, and paired significance tests.
4. **Measure cost**: index-building time and per-query latency, separately.
5. **Demonstrate** everything in an interactive web application.

## 1.4 Scope: what is included and what is not

| Included | Not included (and why) |
|---|---|
| TF-IDF, BM25, Dense (MiniLM), Hybrid RRF, Hybrid Weighted | Training or fine-tuning any model; we use only pretrained weights and corpus statistics |
| Exact (exhaustive) search over all 57,638 passages | Approximate nearest-neighbour indexes (FAISS/HNSW); exact search is fast enough here (17 ms) |
| Preprocessing, BM25 k1/b and fusion settings tuned on the dev split | Cross-encoder reranking, listed as the main future work |
| P, R, F1, MRR, MAP, nDCG at k = 1, 3, 5, 10, 20, 100 | Answer generation (RAG / LLMs); the system returns passages only |
| Paired randomization tests with Holm correction, bootstrap intervals | Query expansion, relevance feedback, LSI/LDA, PageRank, Boolean retrieval, index compression |
| An 8-page Streamlit app with a Presentation page, offline-capable | User accounts, logging, any personal data |

## 1.5 Key results at a glance

| Model | nDCG@10 (test, final) | Original settings | In words |
|---|---:|---:|---|
| TF-IDF | 0.173 | 0.164 | Matches weighted words |
| BM25 | 0.249 | 0.217 | Better word matching: saturation and length normalization |
| Dense (MiniLM) | 0.369 | 0.369 | Matches meaning (+48% over BM25) |
| Hybrid RRF | 0.380 | 0.359 | Equal vote for BM25 and Dense; above Dense but not significantly (p = 0.11) |
| **Hybrid Weighted** | **0.401** | 0.395 | 40% BM25 + 60% Dense normalized scores; best model (+0.032 over Dense, p < 0.01) |

Four findings to remember:

1. **Meaning beats matching** on this data: questions and answers often use different words.
2. **Combining helps**: weighted fusion adds BM25's exact-term evidence to Dense and is the best model.
3. **Tuning helped mostly through preprocessing** (stemming). BM25's k1 and b moved only 0.003 on dev.
4. **Equal-vote fusion (RRF) depends on the weaker model.** It was below Dense in the original version; with
   the improved BM25 it is slightly above, but not significantly. Chapter 7 has every number.

## 1.6 How the pieces fit together

```mermaid
flowchart LR
    D[FiQA corpus<br/>57,638 passages] --> I[Indexing<br/>once, offline]
    I --> M1[TF-IDF]
    I --> M2[BM25]
    I --> M3[Dense]
    M2 --> F[Fusion<br/>RRF / Weighted]
    M3 --> F
    Q[User question] --> M1 & M2 & M3
    M1 & M2 & M3 & F --> R[Ranked passages]
    R --> APP[Streamlit app]
    R --> EV[Evaluator]
    J[Relevance judgments<br/>evaluation only] --> EV
    EV --> REP[Reports, figures,<br/>significance tests]
    REP --> APP
```

There are two distinct phases:

- **Offline (once):** load the corpus, build the TF-IDF matrix and BM25 statistics, encode every passage
  with the neural model (41 minutes on a laptop CPU, then cached to disk), and run the evaluation.
- **Online (per question):** turn the question into the same representation, score every passage, sort,
  return the top *k*. This takes a few milliseconds to about a tenth of a second depending on the model.

## 1.7 What makes this project methodologically sound

These are the points that separate a careful IR experiment from a demo:

- **No label leakage.** The relevance judgments (the "answer key") never reach any model. A test enforces
  this. They are read only by the evaluator and by the app's answer-key display.
- **Dev for choices, test for reporting.** Every tuned setting (preprocessing, k1, b, RRF k, alpha,
  candidate depth) was chosen on the 500-question dev split and frozen before the 648-question test split was
  evaluated. Because the original test results had been seen, we call the new run a follow-up evaluation.
- **Significance testing.** Paired randomization tests with Holm correction, plus 95% bootstrap intervals.
- **Honest negative results.** RRF's gain over Dense is not significant, and BM25 tuning gained only 0.003.
- **Reproducibility.** Pinned library versions, a pinned model revision, content hashes of the data, a
  complete environment record in every report, and an automated test suite (see Chapter 10).
- **Cost measured separately from quality**, with cache state recorded.

## 1.8 Project history

| Stage | What happened |
|---|---|
| Phase 1 | Data loader with strict validation, three baselines, metrics, benchmark CLI, first UI |
| Extension | Hybrid fusion (RRF + weighted), dev-split tuning script, significance and agreement analysis |
| Presentation prep | Redesigned 7-page UI, Query explorer, figures, documentation, deployment and setup guides |
| Presentation branch | Dev experiments (preprocessing, k1 x b, fusion and depth), exact inverted-index BM25, score explanations, error analysis, Presentation page, speaking script ([docs/script.md](../script.md)) |

The reference project consulted for course expectations was a SciDocs scientific-paper search engine by
another student. FinSearch shares its overall structure (loader → common retriever interface → evaluator →
UI) but uses a different dataset, its own code, and none of its numbers. See
[ARCHITECTURE.md › Reference study](../ARCHITECTURE.md).
