"""BEIR FiQA-2018: what the collection contains, measured from the loaded files."""
import streamlit as st
from src.ui import resources, theme
from src.ui.search_service import highlight, query_terms


def render(data_dir, output_dir):
    theme.page_header(
        "The data", "BEIR FiQA-2018",
        "FiQA-2018 task 2 pairs opinion-style personal-finance questions with answer passages from community "
        "finance discussions. All models search one shared passage collection; the binary train / dev / test "
        "relevance judgments are used <b>only</b> for evaluation and tuning — never as model input. "
        "<a href='https://huggingface.co/datasets/BeIR/fiqa' target='_blank'>Dataset card</a> · "
        "<a href='https://github.com/beir-cellar/beir' target='_blank'>BEIR benchmark</a>")
    try:
        summary = resources.summary(data_dir)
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

    theme.section("Splits and relevance judgments",
                  "Train is unused (nothing is trained); dev tunes the fusion settings; test produces every reported number.")
    roles = {"train": "unused — no model is trained", "dev": "fusion tuning", "test": "all reported results"}
    rows = []
    for split, info in summary["splits"].items():
        if info.get("status") != "available":
            rows.append({"Split": split, "Role": roles.get(split, ""), "Status": info.get("status", "unknown")})
            continue
        per_query = info["relevant_per_query"]
        rows.append({"Split": split, "Role": roles.get(split, ""), "Judged queries": info["queries"],
                     "Judgments": info["judgments"], "Relevant / query (mean)": round(per_query["mean"], 2),
                     "Median": per_query["median"], "Min": per_query["min"], "Max": per_query["max"],
                     "Avg. query tokens": round(info["average_query_tokens"], 2)})
    st.dataframe(rows, width="stretch", hide_index=True)

    _example(data_dir)

    theme.section("Collection quirks handled explicitly")
    left, right = st.columns(2, gap="medium")
    with left:
        theme.card("Missing titles and empty passages",
                   f"<b>{summary['empty_or_missing_titles']:,}</b> passages have no title, so results are identified "
                   f"by passage ID rather than an invented headline. <b>{summary['empty_passages']:,}</b> passages "
                   "have no text; they keep their IDs instead of being silently dropped.", icon="🧹")
    with right:
        theme.card("Strict validation",
                   f"Duplicate document IDs: <b>{summary['duplicate_document_ids']}</b>; duplicate query IDs: "
                   f"<b>{summary['duplicate_query_ids']}</b> — loading aborts if any appear. FiQA has no dates, "
                   "authors or links, so none are displayed.", icon="🛡️")
    st.caption(f"Tokenization for these statistics: {summary['tokenization']}. {summary['validation']}")
    with st.expander("Full dataset summary (JSON)"):
        st.json(summary, expanded=False)


def _example(data_dir):
    """One real judged pair, so the audience sees what 'relevant' means in FiQA."""
    for split in ("test", "dev"):
        try:
            queries, qrels = resources.judgments(split, data_dir)
            corpus = resources.corpus(data_dir)
        except Exception:
            continue
        candidates = [q for q in queries if any(qrels[q].values()) and len(queries[q]) > 30] or list(queries)
        if not candidates:
            return
        qid = candidates[min(7, len(candidates) - 1)]
        doc = next(d for d, r in sorted(qrels[qid].items()) if r > 0)
        theme.section("What a judged example looks like", f"A real {split}-split question and one passage judged relevant to it.")
        theme.query_banner(queries[qid], f"Query #{qid} · {sum(r > 0 for r in qrels[qid].values())} relevant passage(s)")
        text, terms = corpus[doc]["text"], query_terms(queries[qid])
        theme.hit_card("✓", doc, highlight(text, terms, 600), badges=(("Judged relevant", "good"),), relevant=True,
                       full_html=highlight(text, terms) if len(text) > 600 else None)
        return
