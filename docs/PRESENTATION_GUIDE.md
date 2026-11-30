# Presentation guide

A demo script, the numbers worth remembering, and answers to the questions an IR examiner is likely to ask.
Every number here is from `outputs/baseline_eval.json` and `outputs/fusion_tuning_dev.json` (see
`docs/RESULTS.md`).

## Before you present (5 minutes)

1. `./run_app.sh` from the repository root, then open **http://localhost:8501**. It runs fully offline: the
   dataset, the MiniLM checkpoint and the passage embeddings are all on disk.
2. **Warm the caches.** On *Search*, run one question with **Hybrid Weighted**. This loads BM25 and Dense once
   (about 10 seconds); afterwards every model answers in under half a second.
3. Open *Evaluation dashboard* once, so the significance tests are computed and cached.
4. Keep the laptop plugged in and stop it from sleeping. Zoom the browser to 90% on a small projector.
5. Slide-ready charts (PNG and SVG) are in `outputs/figures/`.

## The story in one sentence

Financial questions and their answers rarely share words, so meaning-based retrieval beats keyword matching
by 70% — and adding a small, dev-tuned share of keyword evidence to it gives the best system, a further,
statistically significant 7%.

## Suggested 10-minute demo

| Minute | Page | What to do | What to say |
|---|---|---|---|
| 0–1 | **Overview** | Scroll once, top to bottom. | The task, the dataset, the five models; nDCG@10 0.395 for Hybrid Weighted; the pipeline diagram shows indexing once, judgments only at evaluation. |
| 1–3 | **Compare models** | Click the chip **"Is it smart to clear my home loan early?"** (BM25, Dense and Hybrid Weighted are preselected). | BM25's second result is about Amazon voice assistants — it matched the word "smart". Dense finds mortgage-prepayment answers despite almost no shared words. Scroll to the agreement section: the models agree on very few passages, which is why fusion can help. |
| 3–4 | **Search** | Choose **Hybrid Weighted** and click **"Should I pay off my mortgage early or invest the money?"** | Point at the chips under a result: *BM25 #3 → 0.252, Dense #1 → 0.700*. The fused score is 0.3 × normalised BM25 + 0.7 × normalised Dense, and you can read each part. Yellow highlights show exact word overlap. |
| 4–6 | **Query explorer** | Filter **Semantic wins**, type in the question box to pick *"Freelancer: Should I start a second bank account?"* (#929). Then **Hybrid beats Dense**, pick *"Bitcoin Cost Basis Purchases"* (#10601). | These are real judged test questions, with the correct answers outlined in green. In the first, BM25 has nothing correct in its top-10 while Dense ranks the answer #1. In the second, Dense only reaches it at #14 while BM25 has it at #1 — and the hybrid recovers it at #4. This is the evidence behind the averages. |
| 6–8 | **Evaluation dashboard** | Tabs **Quality** → **Significance** → **Fusion tuning (dev)**. | Six metric families at six cutoffs. All differences are significant except Dense vs RRF (p = 0.19). The tuning curves were made on dev only; α = 0.3 was frozen before test. RRF never beats Dense because it gives the weak BM25 list an equal vote. |
| 8–9 | **Efficiency** tab | Point at the scatter. | Dense is about as fast as TF-IDF (17 vs 15 ms) once its embeddings are cached; BM25 (pure-Python `rank_bm25`) dominates hybrid latency at about 235 ms. The one-off cost is encoding 57,638 passages: 41 minutes on CPU. |
| 9–10 | **Methods** | Open the formulas only if asked. | Limitations and next steps: 174 test questions no model answers; reranking; fine-tuning on the unused train split. |

Other good explorer questions: #939 *"How to correct a tax return filed electronically and already approved?"*
(Dense 1.00, BM25 0.00); #5085 *"What is vested stock and yearly dividends?"* (Hybrid 1.00, Dense 0.32, BM25
0.29); #9556 *"How does pre-market trading work?"* (a lexical win: BM25 1.00, Dense 0.00).

## Numbers to remember

| | Value |
|---|---|
| Corpus / test questions / dev questions | 57,638 passages · 648 · 500 |
| nDCG@10 — TF-IDF / BM25 / Dense / RRF / Weighted | 0.164 / 0.217 / 0.369 / 0.359 / **0.395** |
| Dense vs BM25 | +70% relative nDCG@10, p < 0.001 |
| Weighted hybrid vs Dense | +7.1% relative nDCG@10, p < 0.001; better on 150 questions, worse on 110, tied on 388 |
| RRF vs Dense | −2.8%, p = 0.19 (not significant) |
| Recall@100 — Dense / Weighted | 0.706 / 0.703 |
| Chosen on dev | α = 0.3 (BM25 weight), RRF k = 5 |
| Mean latency — TF-IDF / Dense / BM25 / hybrids | 15 / 17 / 216 / 236 ms |
| Top-10 overlap — BM25 vs Dense | Jaccard 0.10 (lexical pair: 0.27) |
| Questions no model answers in its top-10 | 174 of 648 |

## Questions you are likely to be asked

**Why does Dense beat BM25 so clearly?** FiQA questions are short and conversational; answers are long forum
posts that use different words for the same idea (*home loan* vs *mortgage*). BM25 can only score shared
terms. A sentence encoder maps both into a space where meaning, not spelling, determines closeness.

**Then why does adding BM25 help at all?** The two families find different passages (top-10 Jaccard about
0.1). BM25 is precise on exact tokens the encoder blurs — product names, tickers, form numbers, jargon such as
"cost basis". Weighted fusion keeps Dense in charge (70%) and lets BM25 promote passages it is confident
about.

**Why does RRF fail when weighted fusion works?** RRF uses only ranks and gives each list the same vote. When
one component is much weaker (BM25 at 0.22 vs Dense at 0.37), its mistakes get as much say as the stronger
model's. Weighted fusion can down-weight it. The dev sweep shows this for every RRF constant.

**Did you tune on the test set?** No. α and the RRF constant were chosen on the 500-question dev split by
nDCG@10, frozen in `config.py`, and only then was the test split evaluated once. The tuning script refuses to
run on anything but dev.

**Is a 7% improvement real?** A paired randomization test over the 648 questions gives p < 0.001 (10,000
permutations), and it survives a Bonferroni correction for the ten pairwise comparisons.

**Why min-max normalisation?** BM25 scores are unbounded (tens, for typical questions here) and cosine scores lie in [−1, 1];
adding them raw would let BM25 dominate. Min-max per query maps each candidate list to [0, 1] first.

**What is nDCG@10, and why is it the main metric?** It rewards relevant passages near the top with a
logarithmic discount and divides by the best possible ordering, so 1 means perfect. It reflects what a user
sees on the first page, which precision@10 or recall@10 alone do not.

**Why is MAP divided by all relevant documents?** That matches trec_eval's `map_cut`. Dividing by
min(R, k) would inflate MAP for questions with many relevant passages.

**Why is BM25 slower than Dense?** Implementation, not theory: `rank_bm25` scores every document in Python
per query, while Dense is a single 57,638 × 384 matrix-vector product in optimised BLAS. A compiled inverted
index (Lucene, Pyserini) would make BM25 the fastest.

**Was any model trained?** No. TF-IDF and BM25 only compute corpus statistics; MiniLM is a pretrained
checkpoint at a pinned revision. The 5,500-question train split is unused — fine-tuning on it is the obvious
next experiment.

**Could relevance labels have leaked into ranking?** Retrievers are constructed from the corpus alone; a test
asserts that only the corpus crosses the factory boundary. Judgments are read only by the evaluator and by the
Query explorer's answer key, which displays rankings that were already saved.

**What are the limitations?** MiniLM truncates passages at 256 word-pieces; `rank_bm25` is not Lucene BM25;
the dev optimum need not be the test optimum; timings are single runs; and 174 test questions get no correct
passage from any model.

**What would you do next?** Rerank the top-100 fused candidates with a cross-encoder (Dense Recall@100 is
0.71 while nDCG@10 is 0.39, so the right passages are often retrieved but ranked too low); fine-tune the
encoder on the train split; add query expansion for the questions every model misses.
