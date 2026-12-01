# 1. Project overview

## 1.1 The project in one paragraph

**FinSearch** is a search engine for personal-finance questions, built for the DS5603 Information Retrieval
course. A user types a question such as *"Should I pay off my mortgage early or invest the money?"*, and the
system ranks 57,638 answer passages written on community finance Q&A forums, putting the most useful
answers first. We built five ranking methods — **TF-IDF**, **BM25**, **Dense (neural) retrieval** and two
**hybrids** that combine BM25 with Dense — and measured how well each one finds the passages that human
annotators marked as correct, on 648 held-out test questions. The best method, **Hybrid Weighted**, scores
**nDCG@10 = 0.395**, which is 82% better than BM25 and a statistically significant 7.1% better than Dense
alone. Everything is wrapped in an interactive Streamlit web app for search, comparison and analysis.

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
   - TF-IDF — the classic vector-space model (1970s).
   - BM25 — the probabilistic model that is still the industry baseline (1990s).
   - Dense retrieval — a modern neural sentence encoder (2019+).
2. **Improve** on the best baseline by fusing lexical (BM25) and semantic (Dense) evidence — two fusion
   methods, Reciprocal Rank Fusion and weighted score fusion.
3. **Evaluate** rigorously: six standard metric families at six cutoffs, settings chosen on a development
   split only, final numbers on a held-out test split, and paired significance tests.
4. **Measure cost**: index-building time and per-query latency, separately.
5. **Demonstrate** everything in an interactive web application.

## 1.4 Scope: what is included and what is not

| Included | Not included (and why) |
|---|---|
| TF-IDF, BM25, Dense (MiniLM), Hybrid RRF, Hybrid Weighted | Training or fine-tuning any model — we use only pretrained weights and corpus statistics |
| Exact (exhaustive) search over all 57,638 passages | Approximate nearest-neighbour indexes (FAISS/HNSW) — exact search is fast enough here (17 ms) |
| Fusion settings tuned on the dev split | Cross-encoder reranking — listed as the main future work |
| P, R, F1, MRR, MAP, nDCG at k = 1, 3, 5, 10, 20, 100 | Answer generation (RAG / LLMs) — the system returns passages only |
| Paired randomization significance tests | Query expansion, relevance feedback, LSI/LDA, PageRank |
| A 7-page Streamlit app, offline-capable | User accounts, logging, any personal data |

## 1.5 Key results at a glance

| Model | nDCG@10 (test) | In words |
|---|---:|---|
| TF-IDF | 0.164 | Matches words; fooled by common words and very short passages |
| BM25 | 0.217 | Better word matching (+32% over TF-IDF) |
| Dense (MiniLM) | 0.369 | Matches meaning (+70% over BM25) |
| Hybrid RRF | 0.359 | Equal vote for BM25 and Dense — no gain over Dense (not significant) |
| **Hybrid Weighted** | **0.395** | 30% BM25 + 70% Dense scores — the best model (+7.1% over Dense, p < 0.001) |

Three findings to remember:

1. **Meaning beats matching** on this data: Dense is 70% better than BM25 because questions and answers use
   different words.
2. **Fusion helps only when it is weighted.** A small, dev-tuned share of BM25 adds exact-term evidence (names,
   tickers, jargon) that the neural model blurs.
3. **Equal-vote fusion (RRF) does not help** when one component is much weaker — it gives BM25's mistakes as
   much say as Dense's good results.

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
  return the top *k*. This takes 15–250 ms depending on the model.

## 1.7 What makes this project methodologically sound

These are the points that separate a careful IR experiment from a demo:

- **No label leakage.** The relevance judgments (the "answer key") never reach any model. A test enforces
  this. They are read only by the evaluator and by the app's answer-key display.
- **Dev for choices, test for reporting.** The only tuned settings (two fusion parameters) were chosen on the
  500-question dev split and frozen before the 648-question test split was evaluated once.
- **Significance testing.** Every claimed improvement is backed by a paired randomization test.
- **Honest negative results.** RRF does not beat Dense; we report it rather than hide it.
- **Reproducibility.** Pinned library versions, a pinned model revision, content hashes of the data, a
  complete environment record in every report, and 97 automated tests.
- **Cost measured separately from quality**, with cache state recorded.

## 1.8 Project history

| Stage | What happened |
|---|---|
| Phase 1 | Data loader with strict validation, three baselines, metrics, benchmark CLI, first UI |
| Extension | Hybrid fusion (RRF + weighted), dev-split tuning script, significance and agreement analysis |
| Presentation prep | Redesigned 7-page UI, Query explorer, figures, documentation, deployment and setup guides |

The reference project consulted for course expectations was a SciDocs scientific-paper search engine by
another student. FinSearch shares its overall structure (loader → common retriever interface → evaluator →
UI) but uses a different dataset, its own code, and none of its numbers. See
[ARCHITECTURE.md › Reference study](../ARCHITECTURE.md).
