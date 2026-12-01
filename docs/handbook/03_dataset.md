# 3. The dataset: BEIR FiQA-2018

## 3.1 Where it comes from

**FiQA** (Financial Opinion Mining and Question Answering) was a shared challenge at the WWW 2018
conference. Its **Task 2** is opinion-based question answering: given a personal-finance question, find the
answer passages from a collection of community Q&A posts. **BEIR** (Benchmarking Information Retrieval,
Thakur et al., 2021) repackaged it, with 17 other datasets, in one standard format, which is the version we
use.

- Official archive: `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip` (18 MB)
- Dataset card: <https://huggingface.co/datasets/BeIR/fiqa>, licence **CC BY-SA 4.0**
- The passages are historical, unverified forum answers. The app shows a "not financial advice" notice.

Why FiQA suits an IR course project:

- It has **all three splits** (train, dev, test) with judgments, so we can tune on dev and report on test.
- It is a known-hard dataset for lexical retrieval (vocabulary mismatch), so the lexical-vs-semantic story is
  clear.
- At 57,638 passages it is big enough to be realistic, small enough for exact search on a laptop.

## 3.2 Files on disk

After download, `data/fiqa/` contains:

```
data/fiqa/
├── corpus.jsonl      57,638 lines, one passage per line
├── queries.jsonl      6,648 lines, every question of every split
└── qrels/
    ├── train.tsv     14,166 judgments
    ├── dev.tsv        1,238 judgments
    └── test.tsv       1,706 judgments
```

### corpus.jsonl

One JSON object per line:

```json
{"_id": "188672", "title": "", "text": "Many mortgages penalize early payment, and I assume it's possible to disallow it altogether. ..."}
```

- `_id` is a **string**. It is kept exactly as written (leading zeros would be preserved; IDs are never
  converted to numbers).
- `title` is **empty for all 57,638 passages** in FiQA. The app therefore labels results by passage ID and
  never invents a headline.
- `text` is the passage. 38 passages are empty; they are kept (not silently dropped) and simply never match.

### queries.jsonl

```json
{"_id": "10601", "text": "Bitcoin Cost Basis Purchases"}
```

All splits' questions are in one file. A question belongs to a split if it appears in that split's qrels.

### qrels/*.tsv

Tab-separated with a fixed header:

```
query-id	corpus-id	score
10601	568064	1
```

`score` is the relevance label. FiQA is **binary**: every listed pair is 1 (relevant). Anything not listed is
treated as not relevant.

## 3.3 Measured statistics

All values measured from the downloaded files by `python -m src.inspect_dataset` (saved in
`outputs/dataset_summary.json`). Token counts use the project tokenizer (lowercase `\b\w+\b`, no stopword
removal), they are word counts, not the neural model's sub-word counts.

| Statistic | Value |
|---|---:|
| Passages | 57,638 |
| Questions (all splits) | 6,648 |
| Vocabulary (distinct tokens) | 80,426 |
| Average passage length | 138.5 tokens |
| Average question length | 11.1 tokens |
| Passages with empty/missing title | 57,638 (all) |
| Empty passages | 38 |
| Duplicate passage or question IDs | 0 |

| Split | Questions | Judgments | Relevant per question: mean / median / min / max | Our use |
|---|---:|---:|---|---|
| train | 5,500 | 14,166 | 2.58 / 2 / 1 / 23 | **unused**, no model is trained |
| dev | 500 | 1,238 | 2.48 / 2 / 1 / 20 | choosing preprocessing, BM25 k1 and b, and the fusion settings |
| test | 648 | 1,706 | 2.63 / 2 / 1 / 15 | every reported number |

Things these numbers tell you:

- **Questions are 12× shorter than passages.** Short queries give lexical models few words to work with.
- **Most questions have only 1 to 3 relevant passages** out of 57,638. Finding them in the top 10 is a needle-in-
  a-haystack problem, which is why absolute scores (nDCG@10 ≈ 0.4) look low but are normal for FiQA.
- Every test question has at least one relevant passage, so all 648 are evaluated; none is excluded.

Corpus fingerprint (SHA-256 of IDs + text, recorded in every report so a changed corpus is detectable):
`a1e450aa61cedb69583c59deeb8795522089a9c3f6d970b45be85dea5a358d70`.

## 3.4 What a judged example looks like

Test question **#10601**: *"Bitcoin Cost Basis Purchases"*, one relevant passage, **#568064**:

> "As long as the IRS treats bitcoin as property, then whenever you use bitcoin to buy anything you are
> supposed to consider the capital gain or capital loss…"

Note how the question is a terse title while the answer is a conversational explanation. This exact question
is a good demo: BM25 ranks the answer #1, Dense only #14, and the weighted hybrid #4 (Chapter 7).

## 3.5 How the data is loaded and validated (`src/data_loader.py`)

The project deliberately does **not** use BEIR's own loader for reading. It parses the files itself so that it
can reject problems that a dictionary-based loader would silently hide.

| Function | What it does |
|---|---|
| `ensure_dataset(data_dir, download)` | If `data/fiqa/` exists, use it. Otherwise download and unzip the official archive (via `beir.util`). With `download=False` a missing folder is an error. A partial folder is never overwritten. |
| `read_records(path, corpus)` | Reads a JSONL file line by line. Rejects malformed JSON, missing or non-string `_id`/`text`, **duplicate IDs** (a dict would silently keep the last one), empty question text. Null titles become `""`. Errors name the file and line number. |
| `read_qrels(path, corpus, queries)` | Reads a qrels TSV. Requires the exact header, binary labels (0/1), known query and passage IDs, no duplicate pairs. |
| `load_corpus(data_dir)` | **Search path**: returns only the corpus. It never reads any qrels; this is how the app's search pages are kept label-free. |
| `load_fiqa(split, data_dir)` | **Evaluation path**: returns `(corpus, queries_of_split, qrels_of_split)`. |
| `load_judgments(split, corpus, data_dir)` | Questions + qrels for one split, validated against an already-loaded corpus. Used only by the Query explorer's answer key and the Dataset page. |

The validated loader was checked against BEIR's `GenericDataLoader` on the test split: identical corpus,
queries and qrels.

## 3.6 Two separate ID namespaces

Question IDs and passage IDs are independent. In FiQA, **621 ID strings are used both as a question ID and as
a passage ID**, and the code never assumes that a question with ID "x" relates to a passage with ID "x". (Some BEIR datasets filter out
passages whose ID equals the query ID; FinSearch does not, because in FiQA those are unrelated.)

## 3.7 Dataset quirks and how they are handled

| Quirk | Handling |
|---|---|
| No titles anywhere | Results are labelled "Passage &lt;ID&gt;"; nothing is invented |
| 38 empty passages | Kept with their IDs; logged as a warning on load; they never match a query |
| HTML entities in text (`&gt;`, `&amp;`) | Decoded for display only (the app shows `>` instead of `&gt;`) |
| Forum formatting: URLs, doubled quotes `""`, line breaks | Displayed as-is (escaped for safety); not cleaned, to keep the data identical to the benchmark |
| Long passages: 6,864 exceed 256 tokens, 143 exceed 1,000, the longest has 3,056 | Lexical models use the full text; the dense model truncates at 256 word-pieces, so it reads only the beginning of these |
| No dates, authors, links, scores | None are displayed, because none exist in the data |
