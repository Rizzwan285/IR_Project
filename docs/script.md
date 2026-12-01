# FinSearch: presentation speaking script

This script follows the **Presentation** page of the app, section by section, in the same order and with the
same names. Stage directions are in **bold labels**; everything under **Say** is meant to be spoken.

- Target length: about **13 to 14 minutes** including a 3-minute live demo.
- A shorter **7 to 8 minute** version is at the end, together with a **demo fallback plan** and **viva questions**.
- Parts marked *(optional)* can be skipped without breaking the story.
- All numbers below come from the saved results in `outputs/presentation/`. If a number on screen differs,
  trust the screen and say what it shows.

## Before you start

**Action:** Run `./run_app.sh` (or `.venv/bin/python -m streamlit run src/ui/app.py`) at least five minutes
before the talk. Open http://localhost:8501.

**Action:** Warm up the models so the demo is instant: open **Search**, choose **Hybrid Weighted**, search for
"How does pre-market trading work?" once (this builds the TF-IDF and BM25 indexes and loads MiniLM). Then open
**Compare models** and search once. Then open **Presentation** and stay on Section 1.

**Action:** Use the browser at 100 to 125% zoom. Collapse the sidebar (arrow at its top) if the projector is
small; the Previous and Next buttons are on the page.

---

## Section 1: Introduction and objective (about 45 seconds)

**On screen:** Presentation, Section 1.

**Say:**

"Good morning. Our project is called FinSearch. It is an information retrieval system for personal-finance
questions.

The idea is simple. Someone asks a question, for example *should I pay off my mortgage early?* Somewhere in a
large collection of forum answers there may already be a good answer, but it is probably written with
different words. Our system has to find that passage and put it near the top of a ranked list.

So we retrieve and rank existing passages written by people. We do not generate new answers with a language
model.

We chose finance because the questions are real, the vocabulary is specialised, with terms like 401k, IRA and
cost basis, and because there is a public benchmark with relevance judgments, so we can actually measure how
good each method is.

We compare five methods: TF-IDF, BM25, dense retrieval with a pretrained MiniLM model, and two hybrid methods
that combine BM25 and dense retrieval."

**Transition:** "First, the data we work with."

---

## Section 2: Dataset (about 40 seconds)

**On screen:** Section 2. The split bar and the real example.

**Say:**

"We use FiQA-2018, the financial question answering dataset that is part of the BEIR benchmark.

It has three parts. The corpus: 57,638 answer passages from finance forums. The queries: 6,648 questions. And
the relevance judgments, which say which passages answer which question. Here is a real test question,
*Where does the money go when I buy stocks?*, and a passage that is judged relevant: it explains that the money
goes to the seller.

**Action:** Point to the split bar.

The questions are split into train, dev and test. We use **dev**, 500 questions, to choose our settings, and
**test**, 648 questions, only to report results. We do not use the training questions, because none of our
methods is trained on FiQA: TF-IDF and BM25 have no training step and MiniLM is used as it comes."

**Transition:** "Now, how the system is built."

---

## Section 3: System architecture (about 40 seconds)

**On screen:** Section 3. The architecture diagram.

**Say:**

"The system has an offline part and an online part.

**Action:** Point to the upper box.

Offline, once: we load the corpus, preprocess the text for the keyword models, and build a TF-IDF matrix and a
BM25 inverted index. Separately, the MiniLM encoder turns every passage into a vector of 384 numbers. That took
about 41 minutes on a laptop CPU, so we cache the result on disk.

**Action:** Point to the lower box.

Online, for each question: the question gets the same preprocessing for TF-IDF and BM25, and is encoded by
MiniLM for dense retrieval. Each model scores all passages. The two hybrid models combine only BM25 and Dense,
not TF-IDF.

**Action:** Point to the small diagram on the bottom right.

Evaluation is a separate pipeline: benchmark questions go through the same models, and only then do we compare
the ranked lists with the relevance judgments. The judgments are never used to retrieve."

**Transition:** "Before keyword matching, the text has to be turned into terms."

---

## Section 4: Text preprocessing (about 45 seconds)

**On screen:** Section 4. The token rows and the ablation chart.

**Say:**

"Here is one sentence going through our pipeline. First we split it into words and lowercase it. Then we
remove stopwords, very common words like *are*, *on*, *their*. Then Porter stemming cuts words down to a common
stem: *paying* becomes *pay*, *contributions* becomes *contribut*. The stem does not have to be a real word; it
only has to be the same for related words.

**Action:** Point to the chart.

We did not assume this helps. We tested six configurations on the dev questions. Stemming helped the most.
Stopwords plus stemming gave the best BM25 score, 0.265 instead of 0.228, so we selected it.

One honest caveat: the standard stopword list also removes *not* and *interest*, which matter in finance.
Overall it still helped, but it can hurt individual questions.

We do not preprocess the text for dense retrieval, because MiniLM was trained on normal sentences and has its
own tokenizer."

**Transition:** "The first model built on these terms is TF-IDF."

---

## Section 5: TF-IDF (about 40 seconds)

**On screen:** Section 5. The IDF bar chart and the worked example.

**Say:**

"TF-IDF represents each passage as a vector with one weight per word. The weight is term frequency times
inverse document frequency. Term frequency: how often the word appears in this passage. IDF: how rare the word
is in the whole collection.

**Action:** Point to the IDF bars.

These are real numbers from our corpus. *The* appears in about 53,000 of the 57,000 passages, so its IDF is
tiny. *Refinance* appears in only 212 passages, so it gets a high weight. Rare, specific words carry the
information.

The question becomes a vector the same way, and we rank passages by cosine similarity, which compares the
direction of the two vectors.

**Action:** Point to the small table.

In this toy example the passage containing both *refinance* and *mortgage* scores highest.

The main limitation: only shared words count. A passage about *buying a house* gets nothing for a question about
*purchasing a home*."

**Transition:** "BM25 improves on this keyword scoring."

---

## Section 6: BM25 (about 60 seconds)

**On screen:** Section 6. The two curves, then the heatmap.

**Say:**

"BM25 is the standard probabilistic keyword model. It improves on TF-IDF in two ways.

**Action:** Point to the left curve.

First, saturation. In TF-IDF, a word that appears ten times counts ten times as much. In BM25 each extra
repetition adds less and less. The parameter **k1** controls how quickly this saturates.

**Action:** Point to the right curve.

Second, length normalization. A long passage has more chances to contain a word by accident, so BM25 gives the
same matches a bit less credit in a long passage. The parameter **b** controls how strong this is: zero means
no length normalization, one means full normalization.

**Action:** Point to the heatmap.

Our original project simply used the library defaults, k1 = 1.5 and b = 0.75. For this version we tested 30
combinations on the dev questions. The best was k1 = 1.0 and b = 0.5, shown in red. But notice that the gain
is only about 0.003 in nDCG@10: the defaults were already close. The clear lesson is the left column: b = 0,
no length normalization, is worst for every k1.

These are the best values among the ones we tried on this dev set, not universally best values."

**Transition:** "But BM25 still needs the same words in the question and the answer. That is why we added
semantic retrieval."

---

## Section 7: Dense retrieval (about 45 seconds)

**On screen:** Section 7. The table on the left and the scatter plot on the right.

**Say:**

"Dense retrieval uses a pretrained neural encoder, all-MiniLM-L6-v2. It turns any text into a vector of 384
numbers, called an embedding, so that texts with similar meaning get nearby vectors.

**Action:** Point to the table.

The query is *How can I purchase a home?* The first sentence, about a mortgage to buy a house, shares no word
with the query, but has the highest cosine similarity, 0.56. The warranty sentence shares *purchase* and *home*
but means something else, and gets only 0.30. A keyword model would prefer the wrong one. This is called
vocabulary mismatch.

**Action:** Point to the scatter plot.

Here are real embeddings of short phrases, projected to two dimensions: housing phrases, retirement phrases
and tax phrases form their own groups.

Where do the settings come from? The 384 dimensions and the 256 word-piece input limit are fixed by the
pretrained model. We chose MiniLM because it is small, runs on a CPU and is widely used. We do not train it.
All passage embeddings are computed once and cached, so a query needs only one encoding and one matrix
product."

**Transition:** "BM25 and Dense make different mistakes, so we combine them."

---

## Section 8: Hybrid RRF (about 40 seconds)

**On screen:** Section 8. The three ranked lists.

**Say:**

"The first combination is Reciprocal Rank Fusion. It ignores the scores and uses only positions. Each list
gives a passage one divided by k plus its rank.

**Action:** Point to D1 in the lists.

D1 is second in BM25 and first in Dense, so it gets two good contributions and ends up first, even though it was
not first in BM25. A passage that appears in only one list gets only one contribution.

The constant k controls how much the top ranks dominate. A small k gives rank 1 much more than rank 10. We tried
k from 1 to 200 on the dev questions; k = 5 was best. The common default of 60 was clearly worse for us.

*(optional)* With our tuned BM25, RRF now beats Dense on dev, which it did not in our original version."

**Transition:** "RRF gives both lists an equal say. Weighted fusion lets us choose the balance."

---

## Section 9: Hybrid Weighted Score Fusion (about 45 seconds)

**On screen:** Section 9. The table, the stacked bars, then the alpha curve.

**Say:**

"Weighted fusion uses the actual scores. But we cannot simply add them: a BM25 score can be 14 or 30, while a
cosine similarity is between minus one and one. BM25 would dominate completely.

So, for each question, we first rescale each list to the range 0 to 1 with min-max normalization: the best
passage in the list gets 1, the worst gets 0.

Then the final score is alpha times the normalized BM25 score plus one minus alpha times the normalized Dense
score.

**Action:** Point to the stacked bars.

Orange is BM25's part, green is Dense's part. A passage missing from a list gets zero from that list.

**Action:** Point to the alpha curve.

We tried alpha from 0 to 1 in steps of 0.05 on the dev questions. Alpha 0 is pure Dense, alpha 1 is pure BM25.
The best was alpha = 0.4. So Dense keeps 60 percent of the say and BM25 adds keyword evidence. We also tested
how many candidates each model passes in, from 20 to 200, and 200 was best.

Weighted fusion does not have to beat RRF in general; it did on our data."

**Transition:** "Let me summarise the five methods and then show them live."

---

## Section 10: Retrieval comparison and live demo (about 20 seconds, then 2 to 3 minutes of demo)

**On screen:** Section 10. The comparison table.

**Say:**

"In one sentence each: TF-IDF matches weighted words; BM25 matches words with saturation and length
normalization; Dense matches meaning; RRF combines positions; weighted fusion combines normalized scores. Now
the live system."

### Live demo, step 1: keywords win (about 45 seconds)

**Action:** Under *Keywords win*, click **Open in Compare models**. The Compare page opens with the question
*How does pre-market trading work?* and BM25, Dense and Hybrid Weighted side by side. Green marks are passages
the dataset judges relevant.

**Say:**

"This is a real test question. BM25, on the left, finds a relevant passage at rank 1. It contains the exact
term *pre-market*. Dense, in the middle, does not have any relevant passage in its top 100: the exact phrase
matters more here than general meaning. The weighted hybrid still brings the relevant passage into its top 5."

**Action:** Point to the highlighted words in the BM25 result. Then click **Back to the presentation** (top of
the page).

### Live demo, step 2: meaning wins (about 40 seconds)

**Action:** Under *Meaning wins*, click **Open in Compare models** (*Where does the money go when I buy
stocks?*).

**Say:**

"Now the opposite. Dense finds the relevant passage at rank 1: *the money goes to the seller*. BM25 finds
nothing relevant in its top 100, because the answer is phrased differently. The hybrid keeps it near the top,
at rank 2."

**Action:** Click **Back to the presentation**.

### Live demo, step 3: fusion wins, and why (about 60 seconds)

**Action:** Under *Fusion wins*, click **Open in Compare models** (*How do you determine the dividend payout
date for Mutual Funds?*).

**Say:**

"Here neither model is great alone: BM25 has the relevant passage at rank 3 and Dense at rank 7. Combined, it
moves to rank 1, because it is reasonably high in both lists."

**Action:** Click **Back to the presentation**, then under *Fusion wins* click **Explain the top result in
Search**. The Search page opens with Hybrid Weighted. Expand **Why this result?** under result 1.

**Say:**

"This is how its score was calculated. Its BM25 score is rescaled using the smallest and largest BM25 scores
for this question, and multiplied by 0.4. Its cosine similarity is rescaled the same way and multiplied by 0.6.
The bar shows the two parts; they add up exactly to the final score shown on the card. The table below shows
which stemmed words gave the BM25 part."

**Numbers on screen** (verified against the saved test rankings; mention them only if asked):

| | BM25 | Dense |
|---|---:|---:|
| Rank in its own list | 3 | 7 |
| Raw score | 21.67 | 0.586 |
| List min / max | 10.85 / 24.20 | 0.422 / 0.662 |
| Normalized | 0.810 | 0.681 |
| x weight | x 0.4 = 0.324 | x 0.6 = 0.409 |

Final score **0.733** (passage 491472, judged relevant). The BM25 part comes from *determin, dividend, payout,
mutual* and *fund*; the passage does not contain *date*. The runner-up (0.709) is BM25's #2 but only Dense's #20.

**Say (if there is time):** "Dense's own top passage scores only 0.6 here, because BM25 did not retrieve it at
all, so it gets nothing from the keyword side." 

**Action:** Click **Back to the presentation**, then **Next** to Section 11.

**Transition:** "That was single questions. To compare the methods fairly we need metrics over many questions."

---

## Section 11: Evaluation metrics (about 40 seconds)

**On screen:** Section 11. The two ranked lists and the table.

**Say:**

"All metrics compare a ranked list with the relevance judgments. Here both rankings find three of the four
relevant passages in their top 10.

Precision at 10 is the share of the ten results that are relevant, 0.3 for both. Recall at 10 is the share of
all relevant passages that we found, 0.75 for both. F1 balances the two.

But ranking A puts its relevant passages higher. MRR looks at the first relevant result: rank 1 for A, rank 6
for B. MAP averages the precision at every relevant position. And nDCG gives each relevant passage less credit
the lower it appears, using a logarithmic discount, and divides by the best possible score.

So A and B have the same precision and recall, but A has a clearly higher nDCG. That is why nDCG@10 is our main
metric: it rewards putting good answers at the top."

**Transition:** "Now how we ran the experiments."

---

## Section 12: Experimental methodology (about 45 seconds)

**On screen:** Section 12. The workflow diagram and the parameter table.

**Say:**

"Everything was tuned on the 500 dev questions in three steps: first preprocessing, then BM25's k1 and b, then
the fusion settings. Then we froze the values in the configuration file and ran the 648 test questions once.

**Action:** Point to the table.

We separate the kinds of settings. Some are library defaults, like BM25's epsilon. Some are properties of the
pretrained model, like the 384 dimensions. Some are engineering choices, like the batch size of 64, which only
affects speed. And some were tuned on dev: the preprocessing, k1, b, the RRF constant, alpha and the candidate
depth.

To check whether a difference is real and not luck of the questions, we use a paired randomization test with
Holm correction, because we compare ten pairs. We also report 95% bootstrap confidence intervals.

One honest note: we had already seen the test results of our original version, so this test run is a
follow-up evaluation, not a completely fresh one."

**Transition:** "Here are the final results."

---

## Section 13: Final results (about 50 seconds)

**On screen:** Section 13.

**Say:**

**Action:** Point to the interval chart.

"These are nDCG@10 scores on the test questions with 95% confidence intervals. Weighted fusion is best at 0.401,
then RRF at 0.380, Dense at 0.369, BM25 at 0.249 and TF-IDF at 0.173.

**Action:** Point to the original versus final table.

Compared with our original version, tuning improved BM25 from 0.217 to 0.249, mostly because of stemming. The
hybrids improved too. Dense did not change, because none of its settings changed.

Nine of the ten pairwise differences are statistically significant. The one exception is Dense versus RRF: the
test cannot separate them. That does not prove they are equal, it only means the evidence is not strong enough.

**Action:** Point to the latency chart.

On speed: TF-IDF and BM25 take a few milliseconds per question. Dense takes a bit longer, mostly to encode the
question, but is still fast because the passage embeddings are precomputed. The hybrids run both, so they are
the slowest, still well under a tenth of a second.

*(optional)* Our first version used the rank_bm25 library, which loops over every passage in Python and took
about a fifth of a second per question. We rewrote the scoring with an inverted index; it gives exactly the same
scores, checked on all 1,148 dev and test questions, about 46 times faster with the same settings."

**Transition:** "Averages hide a lot, so we also looked at individual questions."

---

## Section 14: Error analysis (about 45 seconds)

**On screen:** Section 14.

**Say:**

**Action:** Point to the stacked bars.

"Green means a relevant passage in the top 10. Yellow is a ranking failure: the model found a relevant passage,
but below rank 10. Red is a retrieval failure: nothing relevant in the top 100. Dense and the hybrids have far
fewer retrieval failures than the keyword models.

159 of the 648 test questions defeat all five models in the top 10. Part of this is the dataset: each question
has only about two or three judged passages, so some of our misses may be good answers that nobody labelled.

**Action:** Point to the table of patterns.

Every method has its own wins. BM25 beats Dense on 53 questions, Dense beats BM25 on 174, and weighted fusion
sometimes hurts, for example when BM25 was right and Dense was very wrong.

And the clearest pattern: when the relevant passage shares less than half of the question's words, BM25 scores
about 0.10 and Dense about 0.27. That is vocabulary mismatch in numbers."

**Action** *(optional, 30 seconds)*: Click **Open "Freelancing Tax implication" in the Query explorer** to show
a question where all models fail, with the judged answer at the bottom. Then **Back to the presentation**.

**Transition:** "To summarise what this covers from the course:"

---

## Section 15: Course concepts covered (about 15 seconds)

**On screen:** Section 15.

**Say:**

"From the course we implemented tokenization, stopwords, stemming and lemmatization, an inverted index, the
vector space model with TF-IDF and cosine similarity, probabilistic retrieval with BM25, embedding-based
retrieval, hybrid fusion, and evaluation with test collections, relevance judgments and all six metrics. We did
not implement Boolean retrieval, PageRank, index compression, learning to rank or RAG; those are outside this
project."

**Transition:** "To conclude."

---

## Section 16: Conclusion and limitations (about 35 seconds)

**On screen:** Section 16.

**Say:**

"We built a complete retrieval system for financial questions with five methods, tuned on dev questions and
evaluated on held-out test questions.

Meaning-based retrieval clearly beats keyword matching on this data, and combining BM25 with Dense is better
still: weighted fusion is our best model. Tuning helped mostly through preprocessing.

The limitations: one dataset, a general-purpose encoder that was not adapted to finance, incomplete relevance
judgments, and timings from one laptop. Natural next steps would be fine-tuning the encoder on the training
questions and re-ranking the top results with a cross-encoder.

Thank you. We are happy to take questions, and the app is open if you would like to try a question of your own."

---

## Short version (7 to 8 minutes)

Use the same pages, but keep only these parts:

| Section | Time | What to keep |
|---|---|---|
| 1. Introduction and objective | 30 s | first two paragraphs |
| 2. Dataset | 30 s | corpus, judgments, dev for tuning, test for results |
| 3. System architecture | 30 s | offline vs online; hybrids use BM25 + Dense |
| 4, 5 | skip | say one line: "TF-IDF and BM25 match words; we use stopwords and stemming, chosen on dev." |
| 6. BM25 | 40 s | saturation and length in one sentence each, then the heatmap |
| 7. Dense retrieval | 40 s | the purchase-a-home table only |
| 8, 9 | 50 s | Section 9 only: why normalize, the formula, alpha = 0.4 from the curve |
| 10. Live demo | 2 min | step 3 only (dividend question): Compare, then Explain in Search |
| 11, 12 | 20 s | "nDCG@10 rewards relevant passages near the top; settings tuned on dev, tested once on test." |
| 13. Final results | 40 s | interval chart and the significance sentence |
| 14, 15 | skip | |
| 16. Conclusion and limitations | 30 s | |

---

## Demo fallback plan

Use these if something goes wrong. Never describe saved results as live retrieval.

- **The app is slow to start.** Keep talking through Sections 1 to 3 (they need no model). If Search is still
  loading at Section 10, say: "The model is still loading, so I will show the saved results of the same
  questions," and use the Query explorer (it reads saved rankings and needs no model).
- **Dense or MiniLM fails to load** (for example, missing model files). TF-IDF and BM25 still work in Search.
  Say: "The neural model is not available on this machine right now. The results for these exact questions are
  saved from our evaluation run," then open **Query explorer**, choose *All questions*, and type the question
  ID or pick it from the list: 9556 (pre-market trading), 6890 (money when I buy stocks), 2724 (dividend payout
  date). The explorer shows each model's saved top 10 and marks the judged relevant passages.
- **No internet.** Nothing is needed once the model, dataset and embedding cache are on the laptop. If the
  model files are missing, use the fallback above.
- **A live query gives an error.** Say "Let me use a prepared question instead" and use the Section 10 buttons,
  which fill in verified questions.
- **The professor asks to skip to results.** Use the section selector at the top of the Presentation page and
  jump to **13. Final results**; Section 14 has the error analysis.

---

## Viva preparation: likely questions with short answers

**What is the objective of the project?**
To retrieve and rank existing answer passages for financial questions, and to compare five retrieval methods,
from keyword matching to neural and hybrid retrieval, on a standard benchmark.

**Why did we select FiQA?**
It is a real financial question answering dataset with relevance judgments, part of the BEIR benchmark, small
enough to run on a laptop, and hard for keyword models because questions and answers often use different words.

**What are relevance judgments?**
Labels saying which passages answer which question (score 1). They are the answer key for evaluation. Every
unlabelled passage is treated as not relevant.

**Why is the training split unused?**
No method is trained: TF-IDF and BM25 have no learned parameters, and MiniLM is used as pretrained. Training
questions would only be needed to fine-tune a model.

**What is the difference between TF-IDF and BM25?**
Both weight matching words by rarity. BM25 adds saturation (repeating a word helps less and less, controlled by
k1) and length normalization (matches in long passages count a bit less, controlled by b).

**What gives a document a good BM25 score?**
Containing the query's rare words, a few times, in a passage that is not unusually long.

**Where did k1 and b come from?**
Originally from the rank_bm25 defaults (1.5 and 0.75). We then tested 30 combinations on dev; k1 = 1.0 and
b = 0.5 were best, but only 0.003 better than the defaults.

**What does IDF measure?**
How rare a word is in the collection: the log of the number of passages divided by the number containing it.
Rare words are more informative.

**What is cosine similarity?**
The cosine of the angle between two vectors: 1 if they point the same way, 0 if they share nothing. It ignores
vector length.

**What are embeddings?**
Vectors of numbers (384 here) produced by a neural network so that texts with similar meaning are close
together.

**Why does Dense retrieval help?**
It matches meaning rather than exact words, so it handles paraphrases and synonyms: *buy a house* and
*purchase a home*.

**What is vocabulary mismatch?**
When the question and a relevant answer use different words for the same thing, so keyword models cannot see
the match.

**How does RRF work?**
Each list gives a passage 1 / (k + rank); the contributions are added. Only positions are used, never raw
scores.

**What does the RRF constant control?**
How strongly the top ranks dominate. Small k: rank 1 counts much more than rank 10. Large k: ranks count more
equally. We tested 1 to 200 on dev and chose 5.

**Why is score normalization necessary?**
BM25 scores are unbounded (often 10 to 30) while cosine similarity lies between -1 and 1. Without rescaling,
BM25 would dominate the sum.

**How did we choose alpha?**
We tried 0 to 1 in steps of 0.05 on the dev questions and took the best dev nDCG@10: alpha = 0.4.

**Why might hybrid retrieval perform worse?**
If one component is very wrong on a question, fusion pulls its wrong passages up. On 61 test questions the
weighted hybrid is at least 0.2 below its better component.

**What does nDCG@10 measure?**
How well the relevant passages are placed in the top 10, giving more credit to higher positions (a log
discount), divided by the score of the perfect ranking so it lies between 0 and 1.

**What is the difference between MRR and MAP?**
MRR only looks at the first relevant result (1 / its rank). MAP averages precision over every relevant result,
so it rewards finding all of them early.

**Why do we separate development and test data?**
If we chose settings on the test questions, the test score would be optimistic: we would be fitting to the
questions we report on. Dev is for choosing, test is for reporting.

**How do we know an improvement is statistically significant?**
We use a paired randomization test: we randomly swap the two models' scores on each question 10,000 times and
see how often a difference as large as ours appears by chance. Holm correction accounts for testing ten pairs.

**Why is Dense retrieval relatively fast in our implementation?**
All passage embeddings are computed in advance. A query needs one encoder pass and one matrix product over
57,638 x 384 numbers, which NumPy does in milliseconds.

**What are the limitations of our project?**
One dataset, a general encoder not adapted to finance, passages truncated at 256 word pieces, incomplete
judgments, 500 dev questions for tuning, and timings on one laptop.

**Which course concepts did we actually implement?**
Tokenization, stopwords, stemming, lemmatization, an inverted index, the vector space model with TF-IDF and
cosine, BM25, dense retrieval, hybrid fusion, test-collection evaluation with six metrics, dev/test tuning and
significance testing. Not Boolean retrieval, PageRank, compression, learning to rank or RAG.

**How could the project be improved further?**
Fine-tune the encoder on the FiQA training questions, re-rank the top candidates with a cross-encoder, use a
finance-aware stopword list, and add approximate nearest-neighbour search for larger collections.

**Is the RRF result better than Dense?**
On test RRF scores 0.380 and Dense 0.369, but the difference is not significant (p = 0.114), so we do not claim
RRF is better.

**Did tuning on dev really help on test?**
Yes for the lexical models and the hybrids: BM25 went from 0.217 to 0.249 and weighted fusion from 0.395 to
0.401. Dense did not change because nothing about it was tuned.
