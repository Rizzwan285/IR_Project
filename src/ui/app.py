"""FinSearch — Financial Information Retrieval (Phase 1 baselines).

Launch: python -m streamlit run src/ui/app.py

Page code renders; it does not retrieve or score. Retrieval lives in
src/ui/search_service.py and src/base_models/, benchmark parsing in
src/ui/report_service.py. Relevance judgments never reach this layer.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from config import DEFAULTS, DATA_DIR, OUTPUT_DIR
from src.data_loader import load_corpus
from src.evaluation.baselines import build_retriever, MODEL_NAMES
from src.evaluation.metrics import FAMILIES
from src.inspect_dataset import summarize_dataset
from src.ui import report_service as reports
from src.ui import theme
from src.ui.search_service import SearchService

SNIPPET = 620
PAGES = ("Search", "Compare models", "Evaluation dashboard", "Dataset information")

st.set_page_config(page_title="FinSearch — Financial Information Retrieval",
                   page_icon="🔎", layout="wide")
theme.inject()


# ----------------------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading the FiQA passage collection…")
def get_corpus(data_dir):
    return load_corpus(data_dir)


@st.cache_resource(show_spinner="Preparing the retrieval model; first-time dense encoding of 57,638 "
                                "passages can take tens of minutes on CPU…")
def get_service(model, data_dir, settings):
    """Cached per (model, data_dir, settings): indexes are built once, not per rerun."""
    corpus = get_corpus(data_dir)
    return SearchService(corpus, build_retriever(model, corpus, settings), model)


@st.cache_data(show_spinner="Inspecting the dataset…")
def get_summary(data_dir):
    return summarize_dataset(data_dir)


@st.cache_data(show_spinner="Reading the benchmark report…")
def get_report(output_dir):
    return reports.load_report(output_dir)


# ----------------------------------------------------------------------------- rendering
def render_hits(response):
    left, right = st.columns([3, 2])
    left.caption(f"**{len(response.results)}** passages · **{response.latency_ms:.1f} ms** end-to-end query latency")
    if not response.results:
        st.info("No passages matched. None of the query terms appear in the collection — "
                "try more descriptive financial wording.")
        return
    for hit in response.results:
        title = f'<span class="fs-docid">{hit.title}</span>' if hit.title else \
                '<span class="fs-docid">no title in FiQA</span>'
        body = hit.passage[:SNIPPET] + ("…" if len(hit.passage) > SNIPPET else "")
        st.markdown(
            f'<div class="fs-hit"><div class="fs-hit-head">'
            f'<span class="fs-rank">{hit.rank}</span>'
            f'<span class="fs-docid">Passage {hit.document_id}</span>{title}'
            f'<span class="fs-score">score {hit.score:.4f}</span></div>'
            f'<div class="fs-passage">{body}</div></div>',
            unsafe_allow_html=True)
        if len(hit.passage) > SNIPPET:
            with st.expander(f"Read the full passage {hit.document_id}"):
                st.write(hit.passage)


def run_search(name, query, k, data_dir):
    """One model, isolated failure: an unavailable model never blocks the others."""
    try:
        render_hits(get_service(name, data_dir, DEFAULTS).search(query, k))
    except Exception as exc:
        st.error(f"{reports.model_label(name)} is unavailable — {type(exc).__name__}: {exc}")
        st.caption("Dense retrieval needs the pretrained checkpoint (network access on first use) and an "
                   "embedding pass over the corpus. Lexical models need only the local dataset.")


def search_page(compare, data_dir):
    model = None
    if not compare:
        model = st.selectbox("Retrieval model", MODEL_NAMES,
                             format_func=lambda n: f"{reports.model_label(n)} — {theme.MODEL_BLURBS[n]}")
    else:
        st.subheader("Side-by-side baseline comparison")
        st.caption("Each model ranks the shared corpus independently. Rankings are **not** fused or combined; "
                   "hybrid retrieval and score fusion are future work.")
    with st.form("search_form"):
        query = st.text_input("Your financial question",
                              placeholder="What is the difference between stocks and bonds?")
        k = st.slider("Number of results", 1, 20, 5)
        submitted = st.form_submit_button("Search passages", type="primary")
    theme.score_help()
    if not submitted:
        return
    if not query.strip():
        st.warning("Enter a financial question to search.")
        return
    names = list(MODEL_NAMES) if compare else [model]
    columns = st.columns(len(names)) if len(names) > 1 else [st.container()]
    for name, column in zip(names, columns):
        with column:
            theme.model_heading(name, reports.model_label(name))
            run_search(name, query, k, data_dir)


def dashboard_page(output_dir):
    st.subheader("Evaluation dashboard")
    try:
        report = get_report(output_dir)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        st.error(f"Cannot read the benchmark report: {exc}")
        return
    if report is None:
        st.info("No benchmark report found yet. Run the evaluation CLI, then reload this page.")
        st.code("python -m src.evaluation.run_baselines --split test --models tfidf bm25 dense\n"
                "python -m src.evaluation.visualizations", language="bash")
        st.caption(f"The dashboard reads `baseline_eval.json` from `{output_dir}`.")
        return

    cells = st.columns(4)
    cells[0].metric("Dataset", report["dataset"].upper())
    cells[1].metric("Split", report["split"])
    cells[2].metric("Passages", f"{report['documents']:,}")
    cells[3].metric("Evaluated queries", f"{report['evaluated_queries']:,}")
    if report["mode"] != "full-split-full-corpus":
        st.warning(f"**Smoke run — not a full test-set result.** Mode `{report['mode']}`: "
                   f"only {report['evaluated_queries']} queries were evaluated, against the full corpus.")
    else:
        st.caption(f"Mode `{report['mode']}` · all judged queries of the split against the full corpus.")
    for row in reports.unavailable_models(report):
        st.warning(f"**{row['model']}: {row['status']}** — {row['reason']}. "
                   "No metrics are reported for it; it is absent from the charts rather than shown as zero.")
    if not reports.successful_models(report):
        st.error("No model completed successfully in this run, so there are no metrics to compare.")
        return

    ks = report["k_values"]
    cutoff = st.selectbox("Evaluation cutoff k", ks, index=ks.index(reports.default_cutoff(report)))
    table = reports.metrics_table(report, cutoff)
    st.markdown(f"**All six metric families at k = {cutoff}** · binary relevance, macro-averaged over "
                f"{report['evaluated_queries']} queries")
    st.dataframe(table.style.format("{:.4f}").highlight_max(axis=0, props="font-weight:700;"),
                 width="stretch")
    st.altair_chart(theme.grouped_bars(table.T, "Metric family", f"Score @{cutoff}",
                                       colors=theme.MODEL_COLORS, y_domain=[0, 1]),
                    use_container_width=True)
    st.caption("Grouped, not stacked: the six families are independent measurements of the same ranking. "
               "The y-axis is the full 0–1 range so scores are not visually exaggerated.")

    st.markdown("**Metric behaviour across cutoffs**")
    family = st.radio("Metric family", FAMILIES, horizontal=True, label_visibility="collapsed")
    curve = reports.curve_table(report, family)
    st.line_chart(curve, height=320, y_label=f"{family}@k", x_label="Cutoff k",
                  color=[theme.MODEL_COLORS[m] for m in curve.columns])

    st.markdown("**Cost: index preparation and query latency, measured separately**")
    timing = reports.timing_table(report)
    st.dataframe(timing, width="stretch")
    latency = timing[["Mean latency (ms)", "Median latency (ms)", "p95 latency (ms)"]]
    st.altair_chart(theme.grouped_bars(latency, "Model", "Milliseconds per query", fmt=".1f"),
                    use_container_width=True)
    st.caption(report.get("timing_definition", ""))

    with st.expander("Every metric family at every cutoff"):
        st.dataframe(reports.full_metrics_table(report).style.format("{:.4f}"), width="stretch")
    with st.expander("Run configuration, provenance and metric policy"):
        st.json(reports.run_configuration(report), expanded=True)
    with st.expander("Model identity, preprocessing and hyperparameters"):
        for card in reports.model_cards(report):
            st.markdown(f"**{card['model']}** · `{card['status']}`")
            st.json({k: v for k, v in card.items() if k not in ("model", "status") and v is not None},
                    expanded=False)
    figures = sorted((Path(output_dir) / "figures").glob("*.png"))
    if figures:
        with st.expander(f"Saved presentation figures ({len(figures)})"):
            for figure in figures:
                st.image(str(figure), caption=figure.stem.replace("_", " "))
    # Reports may live in a subdirectory (outputs/lexical/) while the summary sits in outputs/.
    for summary_path in (Path(output_dir) / "dataset_summary.json",
                         Path(output_dir).parent / "dataset_summary.json"):
        if summary_path.exists():
            with st.expander("Dataset summary recorded alongside this run"):
                st.json(json.loads(summary_path.read_text(encoding="utf-8")), expanded=False)
            break


def dataset_page(data_dir):
    st.subheader("BEIR FiQA-2018")
    st.write("FiQA-2018 task 2 pairs opinionated financial questions with answer passages drawn from "
             "community finance discussions. All models search one shared passage collection. The train, "
             "development and test relevance judgments are binary and are used **only** for offline "
             "evaluation — never as input to retrieval, ranking or corpus representations.")
    st.markdown("[Dataset card](https://huggingface.co/datasets/BeIR/fiqa) · "
                "[BEIR benchmark](https://github.com/beir-cellar/beir)")
    try:
        summary = get_summary(data_dir)
    except Exception as exc:
        st.error(f"Dataset unavailable — {type(exc).__name__}: {exc}")
        st.caption("Download or inspect the collection first:")
        st.code("python -m src.inspect_dataset", language="bash")
        return
    cells = st.columns(4)
    cells[0].metric("Passages", f"{summary['documents']:,}")
    cells[1].metric("Questions", f"{summary['total_queries']:,}")
    cells[2].metric("Vocabulary", f"{summary['vocabulary_size']:,}")
    cells[3].metric("Avg. passage tokens", f"{summary['average_document_tokens']:.1f}")

    st.markdown("**Relevance judgments per split**")
    rows = []
    for split, info in summary["splits"].items():
        if info.get("status") != "available":
            rows.append({"Split": split, "Status": info.get("status", "unknown")})
            continue
        per_query = info["relevant_per_query"]
        rows.append({"Split": split, "Status": "available", "Judged queries": info["queries"],
                     "Evaluated queries": info["evaluated_queries"], "Judgments": info["judgments"],
                     "Relevant/query (mean)": round(per_query["mean"], 2),
                     "Relevant/query (median)": per_query["median"],
                     "Min": per_query["min"], "Max": per_query["max"],
                     "Avg. query tokens": round(info["average_query_tokens"], 2)})
    st.dataframe(rows, width="stretch", hide_index=True)

    st.markdown("**Collection quirks this project handles explicitly**")
    st.markdown(
        f"- **{summary['empty_or_missing_titles']:,}** passages have an empty or missing title, so the "
        "interface shows the passage identifier instead of inventing one.\n"
        f"- **{summary['empty_passages']:,}** passages have no usable text; they keep their original IDs "
        "rather than being silently dropped.\n"
        f"- Duplicate document IDs: **{summary['duplicate_document_ids']}**; duplicate query IDs: "
        f"**{summary['duplicate_query_ids']}** — loading aborts if any are found.\n"
        "- FiQA has **no** publication dates, authors, citation graph or external URLs. None are displayed, "
        "because none exist in the data.")
    st.caption(f"Tokenization for these statistics: {summary['tokenization']}. {summary['validation']}")
    with st.expander("Full dataset summary (outputs/dataset_summary.json)"):
        st.json(summary, expanded=False)


# ----------------------------------------------------------------------------- layout
theme.header()
theme.disclaimer()

page = st.sidebar.radio("Explore", PAGES)
data_dir = st.sidebar.text_input("Data directory", str(DATA_DIR))
output_dir = st.sidebar.text_input("Benchmark output directory", str(OUTPUT_DIR))
st.sidebar.divider()
st.sidebar.markdown("**Phase 1 baselines**")
for name in MODEL_NAMES:
    st.sidebar.caption(f"**{reports.model_label(name)}** — {theme.MODEL_BLURBS[name]}")
st.sidebar.divider()
st.sidebar.caption("No hybrid fusion, reranking or query expansion: those are later phases. "
                   "Relevance judgments are never used at retrieval time.")

if page == "Search":
    search_page(False, data_dir)
elif page == "Compare models":
    search_page(True, data_dir)
elif page == "Evaluation dashboard":
    dashboard_page(output_dir)
else:
    dataset_page(data_dir)
