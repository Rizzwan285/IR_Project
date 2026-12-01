"""Landing page: the project in one screen. Every number is computed from the saved report."""
import streamlit as st
from src.ui import charts, diagrams, resources, theme
from src.ui import report_service as reports

PAGES = (
    ("Presentation", "the project explained section by section"),
    ("Search", "one model, your question, with a score explanation for every result"),
    ("Compare models", "several models side by side on the same question"),
    ("Query explorer", "judged test questions with the answer key"),
    ("Evaluation", "metrics, dev tuning, significance, latency and error analysis"),
    ("Methods", "how each model works and where every setting comes from"),
    ("Dataset", "FiQA-2018 splits and relevance judgments"),
)


def render(data_dir, output_dir):
    theme.hero("DS5603 Information Retrieval · Course project", "FinSearch",
               "We retrieve and rank existing answers to personal-finance questions from 57,638 FiQA forum "
               "passages, and compare five retrieval methods: two keyword models, a neural model, and two "
               "hybrids that combine them.")
    try:
        report = resources.report(output_dir)
    except Exception:
        report = None
    head = reports.headline(report) if report else None
    if head:
        scores = head["scores"]
        stats = [("test questions", f"{report['evaluated_queries']:,}", "judged, held out", False),
                 ("passages searched per question", f"{report['documents']:,}", "", False),
                 (f"best {head['metric']}", f"{head['best_score']:.3f}", theme.label(head["best"]), True,
                  theme.color(head["best"]))]
        if "bm25" in scores and "dense" in scores:
            stats.append(("Dense vs BM25", f"{scores['dense'] / scores['bm25'] - 1:+.0%}", head["metric"], False,
                          theme.color("dense")))
        theme.kpis(stats)
        left, right = st.columns([1.3, 1], gap="large")
        with left:
            theme.section("Results at a glance", f"{head['metric']} on the {report['split']} split. Higher is better.")
            labelled = {theme.label(m): v for m, v in scores.items()}
            st.altair_chart(charts.ranked_bars(labelled, head["metric"], highlight=theme.label(head["best"])),
                            width="stretch")
        with right:
            theme.section("Main findings")
            st.markdown("\n".join(f"- {line}" for line in findings(head)))
    theme.section("How it works", "Indexes are built once. At question time each model ranks every passage; "
                                  "the hybrids combine BM25 and Dense.")
    st.graphviz_chart(diagrams.architecture(), width="stretch")
    theme.section("Pages")
    st.markdown("\n".join(f"- **{name}**: {text}" for name, text in PAGES))
    theme.disclaimer()


def findings(head):
    s = head["scores"]
    lines = []
    if {"dense", "bm25"} <= set(s):
        lines.append(f"Meaning beats keyword matching: Dense scores {s['dense']:.3f} against BM25's {s['bm25']:.3f}, "
                     "because questions and answers often use different words.")
    if {"bm25", "tfidf"} <= set(s):
        lines.append(f"BM25 ({s['bm25']:.3f}) beats TF-IDF ({s['tfidf']:.3f}) thanks to term saturation and "
                     "length normalization.")
    if "hybrid_weighted" in s and "dense" in s:
        better = s["hybrid_weighted"] > s["dense"]
        lines.append(f"Weighted fusion scores {s['hybrid_weighted']:.3f}: "
                     + ("adding a share of BM25 to Dense helps." if better else "it does not beat Dense here."))
    if "hybrid_rrf" in s and "dense" in s:
        lines.append(f"RRF scores {s['hybrid_rrf']:.3f}, "
                     + ("above" if s["hybrid_rrf"] > s["dense"] else "below") + " Dense. It ignores score "
                     "sizes and gives both lists an equal vote.")
    return lines
