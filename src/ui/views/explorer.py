"""Replay judged benchmark questions exactly as evaluated, next to the answer key.

Rankings come from the saved benchmark report (the same lists the metrics were computed
from); relevance judgments are loaded only to mark and explain them. Nothing here
re-ranks or feeds judgments to a retriever.
"""
import random
import pandas as pd
import streamlit as st
from src.ui import report_service as reports
from src.ui import resources, theme
from src.ui.search_service import SearchResponse, SearchResult, highlight, query_terms
from src.ui.views import common

METRIC = "nDCG@10"
SCENARIOS = {
    "All questions": lambda r: pd.Series(True, index=r.index),
    "Hybrid beats Dense": lambda r: r["Hybrid Weighted"] - r["Dense"] >= 0.15,
    "Semantic wins": lambda r: r["Dense"] - r["BM25"] >= 0.4,
    "Lexical wins": lambda r: r["BM25"] - r["Dense"] >= 0.3,
    "Every model misses": lambda r: (r.max(axis=1) == 0),
}


def _scenario_counts(outcomes):
    counts = {}
    for name, rule in SCENARIOS.items():
        try:
            counts[name] = int(rule(outcomes).sum())
        except KeyError:  # a model needed by this scenario is missing from the report
            counts[name] = 0
    return counts


def render(data_dir, output_dir):
    theme.page_header(
        "Benchmark replay", "Query explorer",
        "Pick one of the judged test questions and see each model's top-10 <b>exactly as it was scored</b>, with the "
        "passages FiQA marks as correct answers flagged in green. This is where the numbers on the Evaluation "
        "page come from.")
    try:
        report = resources.report(output_dir)
    except Exception as exc:
        st.error(f"Cannot read the benchmark report: {exc}")
        return
    if report is None or not reports.successful_models(report) or not report.get("query_ids"):
        theme.note("No benchmark rankings found. Run the evaluation first: "
                   "<code>python -m src.evaluation.run_baselines --split test</code>", "info")
        return
    try:
        queries, qrels = resources.judgments(report["split"], data_dir)
    except Exception as exc:
        st.error(f"Cannot load the {report['split']} judgments: {type(exc).__name__}: {exc}")
        return
    version = resources.stamp(output_dir)
    outcomes = resources.outcomes(output_dir, METRIC, version)
    counts = _scenario_counts(outcomes)
    available = [m["model"] for m in reports.successful_models(report)]

    top_left, top_right = st.columns([3, 1], vertical_alignment="bottom")
    with top_left:
        scenario = theme.segmented("Show questions where…", list(SCENARIOS), default="All questions",
                                   key="explorer_scenario", format_func=lambda s: f"{s} ({counts[s]})")
    try:
        pool = outcomes[SCENARIOS[scenario](outcomes)]
    except KeyError:
        pool = outcomes
    if pool.empty:
        theme.note("No question in this report matches that scenario.", "info")
        return
    if "Dense" in pool and "BM25" in pool and scenario != "All questions":
        pool = pool.reindex((pool["Dense"] - pool["BM25"]).abs().sort_values(ascending=False).index)
    options = [qid for qid in pool.index if qid in queries]
    if not options:
        theme.note("None of the questions in this report appear in the loaded judgments — check that the data "
                   "directory matches the report.", "info")
        return
    key = "explorer_query"
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    with top_right:
        if st.button("Random question", icon=":material/casino:", width="stretch"):
            st.session_state[key] = random.choice(options)
    qid = st.selectbox(f"Judged {report['split']} question ({len(options)} available)", options, key=key,
                       format_func=lambda q: f"{queries[q][:120]}  ·  #{q}")

    relevant = {d for d, r in qrels.get(qid, {}).items() if r > 0}
    theme.query_banner(queries[qid], f"Query #{qid} · {len(relevant)} passage{'s' * (len(relevant) != 1)} judged "
                                     f"relevant · {report['split']} split · {report['documents']:,} candidate passages")

    names = st.pills("Models", theme.MODEL_ORDER, selection_mode="multi", key="explorer_models",
                     default=[m for m in ("bm25", "dense", "hybrid_weighted") if m in available] or available[:3],
                     format_func=theme.label)
    names = [m for m in theme.MODEL_ORDER if m in (names or []) and m in available]
    if not names:
        st.info("Select at least one model.")
        return

    tiles = []
    for name in names:
        row = next(m for m in reports.successful_models(report) if m["model"] == name)
        scores = row["per_query"][qid]
        first = round(1 / scores["MRR@100"]) if scores.get("MRR@100") else None
        tiles.append((theme.label(name), f"{scores[METRIC]:.3f}",
                      f"{METRIC} · first correct answer at "
                      + (f"<b>rank {first}</b>" if first else "<b>not in top-100</b>"), False))
    theme.kpis(tiles)

    columns = st.columns(len(names), gap="medium")
    corpus = resources.corpus(data_dir)
    for name, column in zip(names, columns):
        hits = reports.per_query_rankings(report, name, qid, 10)
        response = SearchResponse(name, [SearchResult(i, d, "", corpus[d]["text"], s) for i, (d, s) in
                                         enumerate(hits, 1)], 0.0)
        found = sum(1 for d, _ in hits if d in relevant)
        with column:
            theme.model_heading(name, f"<b>{found}/{len(relevant)}</b> correct<br>in top-10")
            common.render_hits(response, queries[qid], snippet=260, relevant=relevant, compact=True,
                               show_overlap=False)

    theme.section("Answer key", "Every passage judged relevant for this question, and where each model ranked "
                                "it in its saved top-100 list.")
    for doc in sorted(relevant):
        ranks = []
        for name in names:
            full = reports.per_query_rankings(report, name, qid, 100)
            position = next((i for i, (d, _) in enumerate(full, 1) if d == doc), None)
            ranks.append(f"{theme.label(name)} <b>{'#' + str(position) if position else '>100'}</b>")
        terms = query_terms(queries[qid])
        text = corpus[doc]["text"]
        theme.hit_card("✓", doc, highlight(text, terms, 600), badges=(("Judged relevant", "good"),),
                       breakdown=ranks, relevant=True, full_html=highlight(text, terms) if len(text) > 600 else None)
