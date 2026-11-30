"""Landing page: the project story in one screen, with every headline number computed."""
import streamlit as st
from src.ui import charts, resources, theme
from src.ui import report_service as reports

PIPELINE = """
digraph G {
  rankdir=LR; bgcolor="transparent"; nodesep=0.28; ranksep=0.42; pad=0.1;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#D9E2E9",
        fillcolor="#FFFFFF", fontcolor="#13293D", penwidth=1.2, margin="0.16,0.08"];
  edge [color="#8496A5", arrowsize=0.65, penwidth=1.1];

  corpus [label="FiQA-2018 corpus\\n57,638 answer passages", shape=cylinder, fillcolor="#EDF2F6"];
  q [label="Financial question", fillcolor="#0C2233", fontcolor="#FFFFFF", color="#0C2233"];

  subgraph cluster_index { label="Indexing (once, offline)"; fontname="Helvetica"; fontsize=10;
    fontcolor="#556B7D"; color="#D9E2E9"; style="rounded,dashed";
    tfidf_i [label="Sparse TF-IDF matrix"]; bm25_i [label="BM25 term statistics"];
    dense_i [label="MiniLM embeddings\\n384-d · disk cache"]; }

  subgraph cluster_models { label="Retrieval models"; fontname="Helvetica"; fontsize=10;
    fontcolor="#556B7D"; color="#D9E2E9"; style="rounded,dashed";
    tfidf [label="TF-IDF · cosine", color="#257de0", penwidth=2];
    bm25 [label="BM25 · Okapi", color="#f47230", penwidth=2];
    dense [label="Dense · exact cosine", color="#00b894", penwidth=2]; }

  fusion [label="Fusion of BM25 + Dense\\nRRF · weighted (α tuned on dev)", color="#e24d8b", penwidth=2];
  ranked [label="Ranked passages\\n→ this app", fillcolor="#E3F3F1", color="#0E7C74"];
  qrels [label="Relevance judgments\\n(evaluation only)", shape=note, fillcolor="#FFF9EA", color="#F0DDB0"];
  metrics [label="P · R · F1 · MRR · MAP · nDCG\\n+ significance · latency", fillcolor="#E3F3F1", color="#0E7C74"];

  { rank=same; corpus; q; }
  corpus -> tfidf_i; corpus -> bm25_i; corpus -> dense_i;
  tfidf_i -> tfidf; bm25_i -> bm25; dense_i -> dense;
  q -> tfidf; q -> bm25; q -> dense;
  bm25 -> fusion; dense -> fusion;
  tfidf -> ranked; bm25 -> ranked; dense -> ranked; fusion -> ranked;
  ranked -> metrics; qrels -> metrics;
}
"""

PAGES = (
    ("🔎", "Search", "Ask your own question and watch one model rank 57,638 passages, with query words highlighted "
                     "and the hybrid score broken down."),
    ("⚖️", "Compare", "One question, several models side by side — and how much their top results overlap."),
    ("🎯", "Query explorer", "Replay judged test questions with the answer key: see exactly where each model "
                             "found (or missed) the correct passages."),
    ("📊", "Evaluation", "Six metric families at six cutoffs, significance tests, agreement, cost and the dev-split "
                        "fusion tuning."),
    ("🧮", "Methods", "The formulas behind TF-IDF, BM25, dense retrieval, fusion and every metric."),
    ("🗂️", "Dataset", "What FiQA-2018 contains, its splits and judgments, and the quirks we handle."),
)


def _pct(value):
    return f"+{value:.0%}" if value >= 0 else f"{value:.0%}"


def render(data_dir, output_dir):
    try:
        report = resources.report(output_dir)
    except Exception:
        report = None
    head = reports.headline(report) if report else None
    chips = ["BEIR FiQA-2018", "57,638 passages", "TF-IDF · BM25 · Dense · Hybrid", "6 metric families",
             "Dev-tuned, test-reported"]
    theme.hero("DS5603 Information Retrieval · Course project", "FinSearch",
               "Finding answers to real personal-finance questions in a large collection of community answers — "
               "comparing classic lexical retrieval, neural semantic retrieval and their fusion, measured end to end.",
               chips)

    if head:
        best, scores = head["best"], head["scores"]
        tiles = [("Test questions", f"{report['evaluated_queries']:,}", "judged, held out", False),
                 ("Passages searched", f"{report['documents']:,}", "per question, exact search", False),
                 (f"Best {head['metric']}", f"{head['best_score']:.3f}", f"<b>{theme.label(best)}</b>", True)]
        if "bm25" in scores and best != "bm25":
            tiles.append(("Gain over BM25", _pct(head["gain_over"]["bm25"]), f"relative {head['metric']}", False))
        if "dense" in scores and best != "dense":
            tiles.append(("Gain over Dense", _pct(head["gain_over"]["dense"]), f"relative {head['metric']}", False))
        theme.kpis(tiles)

    theme.section("The problem", "")
    left, mid, right = st.columns(3, gap="medium")
    with left:
        theme.card("The task", "Ad-hoc passage retrieval: given a financial question, rank the passages that answer "
                   "it from a fixed collection of 57,638 answers written on community finance Q&amp;A forums.",
                   icon="❓")
    with mid:
        theme.card("Why it is hard", "Questions and answers rarely share wording — <i>“Is it smart to clear my "
                   "home loan early?”</i> vs. a passage about <i>“prepaying a mortgage”</i>. Exact term matching "
                   "misses paraphrases; meaning-based models must bridge the vocabulary gap.", icon="🧩")
    with right:
        theme.card("What we measure", "Precision, Recall, F1, MRR, MAP and nDCG at k = 1…100 on 648 held-out "
                   "questions with human relevance judgments — plus paired significance tests and query latency.",
                   icon="📏")

    if head:
        theme.section("Results at a glance", f"{head['metric']} on the {report['split']} split — higher is better.")
        left, right = st.columns([1.35, 1], gap="large")
        with left:
            labelled = {theme.label(m): v for m, v in head["scores"].items()}
            st.altair_chart(charts.ranked_bars(labelled, head["metric"], highlight=theme.label(head["best"])),
                            width="stretch")
        with right:
            _findings(report, head, output_dir)

    theme.section("How a question flows through FinSearch",
                  "Indexes are built once from the corpus; relevance judgments are used only to score the output.")
    st.graphviz_chart(PIPELINE, width="stretch")

    theme.section("Tour of this app", "Use the navigation on the left.")
    for row in (PAGES[:3], PAGES[3:]):
        for column, (icon, title, text) in zip(st.columns(3, gap="medium"), row):
            with column:
                theme.card(title, text, icon=icon)
    st.write("")
    theme.disclaimer()


def _p_value(significance, a, b):
    if significance is None or significance.empty:
        return None
    la, lb = theme.label(a), theme.label(b)
    row = significance[((significance["A"] == la) & (significance["B"] == lb)) |
                       ((significance["A"] == lb) & (significance["B"] == la))]
    return float(row["p-value"].iloc[0]) if len(row) else None


def _sig_text(p):
    if p is None:
        return ""
    return " Statistically significant (p < 0.001)." if p < 0.001 else (
        f" Statistically significant (p = {p:.3f})." if p < 0.05 else f" Not statistically significant (p = {p:.2f}).")


def _findings(report, head, output_dir):
    scores, gains = head["scores"], head["gain_over"]
    metric = head["metric"]
    try:
        significance = resources.significance(output_dir, metric, resources.stamp(output_dir))
    except Exception:
        significance = None
    items = []
    if {"dense", "bm25"} <= set(scores):
        rel = scores["dense"] / scores["bm25"] - 1
        items.append(("Meaning beats matching", f"Dense {_pct(rel)} over BM25",
                      "Questions and answers share little vocabulary, so semantic embeddings win clearly."
                      + _sig_text(_p_value(significance, "dense", "bm25"))))
    if {"bm25", "tfidf"} <= set(scores):
        rel = scores["bm25"] / scores["tfidf"] - 1
        items.append(("BM25 beats TF-IDF", f"{_pct(rel)} relative",
                      "Term-frequency saturation and length normalisation matter."
                      + _sig_text(_p_value(significance, "bm25", "tfidf"))))
    if head["best"].startswith("hybrid") and "dense" in scores:
        items.append(("Fusion helps — when weighted", f"{theme.label(head['best'])} {_pct(gains['dense'])} over Dense",
                      "A small, dev-tuned BM25 share adds exact-term evidence the encoder misses."
                      + _sig_text(_p_value(significance, head["best"], "dense"))))
    if "hybrid_rrf" in scores and "dense" in scores and scores["hybrid_rrf"] < scores["dense"]:
        items.append(("…but not by equal votes", f"Hybrid RRF {_pct(scores['hybrid_rrf'] / scores['dense'] - 1)} "
                      "vs Dense", "Rank fusion gives the much weaker BM25 list an equal vote and gains nothing over "
                      "Dense." + _sig_text(_p_value(significance, "hybrid_rrf", "dense"))))
    for title, big, text in items:
        theme.html_block(f'<div class="fs-card fs-finding" style="margin-bottom:.6rem"><h4>{theme.esc(title)}</h4>'
                         f'<div class="big">{theme.esc(big)}</div><p class="muted">{theme.esc(text)}</p></div>')
