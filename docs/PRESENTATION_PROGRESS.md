# Presentation branch: progress checklist

Branch `presentation`, created from `main` at `2d7c206` ("Updated docs"), the last commit of the
original five-model project. Worked on in a separate worktree so the expanded `improvement` work
(uncommitted in the main checkout) is untouched. Original artifacts stay in `outputs/` and
`outputs/original/`; new experiments write to `outputs/presentation/`.

## Phase 1: baseline
- [x] Audit repository, branch, preserve original results
- [x] Existing suite: 97 passed (offline)
- [x] WordNet data installed for lemmatization (`python -m nltk.downloader wordnet omw-1.4`)

## Phase 2/3: experiments (dev split only)
- [ ] Exact-equivalent sparse BM25 scorer, verified against `rank_bm25`
- [ ] Preprocessing ablation (TF-IDF, BM25)
- [ ] BM25 k1 x b grid (30 points)
- [ ] RRF k, weighted alpha, candidate depth retuning
- [ ] Freeze configuration, follow-up test evaluation
- [ ] Bootstrap CIs, Holm correction, latency benchmark with warmup and repeats
- [ ] Query-wise error analysis, verified demo queries

## Phase 2/4: application and documents
- [ ] Theme cleanup, shorter copy, no em dashes
- [ ] Score explanations (TF-IDF, BM25, Dense, RRF, Weighted)
- [ ] Presentation tab (16 sections)
- [ ] docs/script.md
- [ ] Handbook, README, docs updated
- [ ] Tests extended, full suite green, end-to-end smoke test
