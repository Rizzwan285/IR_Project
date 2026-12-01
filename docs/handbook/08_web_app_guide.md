# 8. The web application

FinSearch's interface is a Streamlit app (`src/ui/`). Start it with `./run_app.sh` (Linux/macOS) or
`run_app.bat` (Windows) and open <http://localhost:8501>.

## 8.1 Layout and navigation

- **Left sidebar (dark navy):** the FinSearch logo, the **Navigate** menu (seven pages), a **Retrieval models**
  legend showing each model's colour and family, and — in local mode only — a **Configuration** expander with
  the data and report folders (hidden in public deployments).
- **Main area:** the selected page. Every page starts with a small coloured *eyebrow* label, a title and a
  one-sentence description.

### Model colours

Each model always has the same colour on every page and in every saved figure, so the audience learns it once:

| Model | Colour | Family |
|---|---|---|
| TF-IDF | blue `#257de0` | Lexical |
| BM25 | orange `#f47230` | Lexical |
| Dense | aqua `#00b894` | Semantic |
| Hybrid RRF | violet `#6a4ce2` | Hybrid |
| Hybrid Weighted | magenta `#e24d8b` | Hybrid |

The palette was checked with a colour-vision-deficiency validator (every adjacent pair stays distinguishable
for colour-blind viewers). Text is never written in a model colour; a coloured dot or bar sits beside it.

## 8.2 Overview

The landing page for the presentation.

1. **Hero banner:** project name, one-sentence pitch, and chips (dataset, passages, models, metrics, protocol).
2. **KPI tiles:** test questions (648), passages searched (57,638), best nDCG@10 (0.395, Hybrid Weighted), gain
   over BM25 (+82%), gain over Dense (+7%). All computed from the report at runtime.
3. **The problem:** three cards — the task, why it is hard (vocabulary gap), what we measure.
4. **Results at a glance:** a horizontal bar chart of nDCG@10 per model (best highlighted) and **key-finding
   cards**, each with its significance result taken from the live significance test.
5. **How a question flows through FinSearch:** the pipeline diagram (indexing → models → fusion → ranked
   passages → metrics, with judgments entering only at evaluation).
6. **Tour of this app:** one card per page.

If no report exists, the Overview still shows the story but omits results rather than inventing them.

## 8.3 Search

For trying one model on any question.

| Control | Behaviour |
|---|---|
| **Try an example question** chips | Clicking one fills the question box and searches immediately. The first chip, *"Is it smart to clear my home loan early?"*, is the best lexical-vs-semantic demo. |
| **Your financial question** | Type and press **Enter** to search. |
| **Retrieval model** | TF-IDF · BM25 · Dense · Hybrid RRF · Hybrid Weighted (default). Switching re-runs the same question instantly. |
| **Passages per model** | 1–20 (default 5). |
| **Search passages** button | Also searches; with an empty box it shows a reminder. |

**Results** appear below a green banner — **"Top 5 for “your question” · Model"** — that states exactly which
question and model they belong to. Then a model header (latency in ms) and one **result card** per passage:

- **Rank badge** (dark square) and **passage ID**.
- **"n/m key terms"** badge: how many of the question's content words (stopwords like *what, is, the*
  excluded) occur in the passage. A Dense result with "0/3 key terms" that is still a good answer is the
  clearest proof of semantic matching. (TF-IDF and BM25 still score stopwords, with low weight, so a lexical
  result can show 0/n key terms when it matched only a stopword — that is exactly the TF-IDF weakness of
  Chapter 5.)
- **Score bar** (in the model's colour) relative to the #1 result, and the raw score. Scores are only
  comparable *within* one model's list.
- **Passage text** with the question's words **highlighted in yellow**, clipped with "Read full passage ▸" to
  expand in place.
- For hybrids, **breakdown chips**: e.g. `BM25 #3 → 0.252 · Dense #1 → 0.700` — the passage's rank in each
  component list and how much each contributed to the fused score.

The grey note under the controls reminds the audience that a live question has no judgments, so its accuracy
cannot be measured — that is what the Query explorer is for.

## 8.4 Compare models

The same controls, but **Models to compare** is a multi-select (default BM25, Dense, Hybrid Weighted). Results
appear in side-by-side columns (each with its own latency; a failing model shows its error only in its own
column).

Below the columns: **How much do the models agree on this question?**

- **KPI tiles:** distinct passages across all lists, passages found by every model (consensus), passages found
  by only one model.
- **Jaccard heatmap:** overlap of each pair's top-k (1 = identical, 0 = disjoint).
- **Rank table:** every passage retrieved by any model, its rank in each model ("—" = not in that model's
  top-k), sorted with consensus passages first.

## 8.5 Query explorer

Replays the **648 judged test questions exactly as they were evaluated** — the rankings come from the saved
report, not from a new search — with the answer key.

| Control | Meaning |
|---|---|
| **Show questions where…** | All questions (648) · Hybrid beats Dense (81) · Semantic wins (136) · Lexical wins (41) · Every model misses (174). Filtered lists are sorted by the size of the Dense–BM25 gap, so the most striking examples come first. |
| **Random question** | Picks a random question from the current filter. |
| **Judged test question** | Searchable drop-down (type to filter); shows the question text and ID. |
| **Models** | Which models' top-10 lists to show (default BM25, Dense, Hybrid Weighted). |

Then: a **question banner** (text, ID, number of relevant passages), one **KPI tile per model** (its nDCG@10 for
this question and the rank of its first correct answer within the top 100), the **top-10 columns** with judged
relevant passages outlined in **green** with a "✓ Judged relevant" badge and "k/R correct in top-10" in each
header, and finally the **Answer key**: every relevant passage with its rank in each model's top 100 ("> 100"
if absent).

This page is where the averages become concrete: you can show the audience *why* a model scored what it did.

## 8.6 Evaluation dashboard

Header tiles (dataset/split, judged questions, candidate passages, models evaluated) and warnings: a smoke run
is labelled "not a full test-set result"; a failed or skipped model is listed with its reason and left out of
the charts rather than drawn as zero. Seven tabs:

| Tab | Contents | How to read it |
|---|---|---|
| **Quality** | Cutoff selector (@1…@100); table of all six metric families (best per column in bold teal); grouped bar chart | Grouped, not stacked: the families are independent. The y-axis is always 0–1 so small differences are not exaggerated. |
| **Across cutoffs** | Metric-family selector; one line per model over k = 1…100; full table in an expander | Precision falls and recall rises with k; the model order stays the same at every k. |
| **Significance** | Metric selector; table of all 10 pairs (means, Δ, relative Δ, p-value, wins/ties/losses, significant at 0.05 and after Bonferroni); diverging win/tie/loss bars | Blue = first model better, red = second model better, grey = tie. p = 0.0001 is the smallest value a 10,000-permutation test can report. |
| **Agreement** | Top-k selector; 5×5 mean-Jaccard heatmap over all test questions | Lexical pair 0.27, lexical vs Dense ≈ 0.09: complementary evidence. |
| **Efficiency** | Quality-vs-latency scatter (log x-axis); latency bars (mean/median/p95); initialization bars; timing table | Up and to the left is better. |
| **Fusion tuning (dev)** | The two dev sweeps (α and RRF k) with Dense and BM25 reference lines and the chosen point marked | Shows the protocol: choices made on dev, never on test. |
| **Provenance** | Run configuration (hashes, versions, CPU), model cards (checkpoint, revision, hyperparameters), the saved slide figures, dataset summary | Everything needed to reproduce or audit the numbers. |

## 8.7 Methods

Three tabs: **Retrieval models** (one card per model: formula rendered with LaTeX, plain-language explanation,
settings used, strength and limitation), **Evaluation metrics** (formula and one-line meaning for each of the six
families), **Experimental protocol** (train/dev/test discipline, no label leakage, significance testing, fair cost
measurement). Useful when an examiner asks "how exactly is X computed?".

## 8.8 Dataset information

Live statistics (passages, questions, vocabulary, average length), the per-split judgment table with each
split's role, a real judged example (question + relevant passage), and the collection quirks the project
handles. The full summary JSON is in an expander.

## 8.9 Design decisions worth knowing

| Decision | Reason |
|---|---|
| **One fixed light theme** (`.streamlit/config.toml`: `base = "light"`) with explicit colours | The first version styled text for the OS dark mode while Streamlit's background stayed white, making text invisible on dark-mode laptops. A single theme removes the mismatch and suits projectors. |
| **Live search (no form)** | In a form, editing the question did nothing until "Search" was pressed, leaving old results under a new question. Now every committed change re-runs the search and results are labelled with their question. |
| **Results labelled with their question** | So a result list can never be mistaken for another question's. |
| **Inline "Read full passage"** | Expanding inside the card keeps long result lists compact. |
| **HTML-escaped passages, `$` neutralised** | Forum text contains `<`, `&`, and dollar signs that would otherwise be interpreted as HTML or LaTeX. |
| **Model-specific score bars, no cross-model score comparison** | Scores have different scales per model. |
| **Caching** (`resources.py`) | Indexes are built once per server; switching models or pages is instant afterwards. |
| **Segmented controls as styled radios** | Streamlit's test framework can drive radios but not single-select segmented controls, keeping the UI testable. |
| **Public mode** (`FINSEARCH_PUBLIC=1`) | Hides the folder inputs so visitors of a deployed app cannot point it at arbitrary server paths. |

## 8.10 Performance in the app

- First load of the app: the corpus (~1–2 s). First use of each model: TF-IDF/BM25 ~3 s, Dense ~5 s (cache), a
  hybrid ~10–15 s (both components). After that, every search takes 15–250 ms.
- Memory: about 1.2 GB with all models loaded.
- Before presenting, run one Hybrid Weighted search to load everything.
