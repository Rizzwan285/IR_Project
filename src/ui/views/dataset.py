"""BEIR FiQA-2018: what the collection contains, measured from the loaded files."""
import altair as alt
import pandas as pd
import streamlit as st
from src.ui import charts, resources, theme
from src.ui.search_service import highlight, query_terms

ROLES = {"train": "not used (nothing is trained)", "dev": "choosing settings", "test": "reporting results"}
SPLIT_COLORS = {"train": "#C8CEDD", "dev": "#D99A1E", "test": "#3346C2"}


def split_chart(summary, height=120):
    rows = [{"Split": s, "Questions": i["queries"], "Role": ROLES[s]} for s, i in summary["splits"].items()
            if i.get("status") == "available"]
    frame = pd.DataFrame(rows)
    order = [r["Split"] for r in rows]
    bars = alt.Chart(frame).mark_bar(height=34).encode(
        x=alt.X("Questions:Q", stack="zero", title="judged questions"),
        color=alt.Color("Split:N", sort=order, scale=alt.Scale(domain=order, range=[SPLIT_COLORS[s] for s in order])),
        order=alt.Order("Split:N", sort="descending"),
        tooltip=["Split:N", "Questions:Q", "Role:N"])
    return charts.style(bars, height)


def render(data_dir, output_dir):
    theme.page_header("Dataset", "FiQA-2018 from the BEIR benchmark: personal-finance questions paired with "
                                 "answer passages from community finance forums. "
                                 "<a href='https://github.com/beir-cellar/beir' target='_blank'>BEIR</a>")
    try:
        summary = resources.summary(data_dir)
    except Exception as exc:
        st.error(f"Dataset unavailable. {type(exc).__name__}: {exc}")
        st.code("python -m src.inspect_dataset", language="bash")
        return
    theme.kpis([("passages", f"{summary['documents']:,}", "", False),
                ("questions", f"{summary['total_queries']:,}", "", False),
                ("distinct words", f"{summary['vocabulary_size']:,}", "before stopwords and stemming", False),
                ("average passage", f"{summary['average_document_tokens']:.0f} words", "", False)])

    theme.section("Splits", "Each question belongs to one split. Every split searches the same passages.")
    st.altair_chart(split_chart(summary), width="stretch")
    rows = []
    for split, info in summary["splits"].items():
        if info.get("status") != "available":
            rows.append({"Split": split, "Used for": ROLES.get(split, ""), "Status": info.get("status", "unknown")})
            continue
        per_query = info["relevant_per_query"]
        rows.append({"Split": split, "Used for": ROLES.get(split, ""), "Questions": info["queries"],
                     "Judgments": info["judgments"], "Relevant per question (mean)": round(per_query["mean"], 2),
                     "Min": per_query["min"], "Max": per_query["max"],
                     "Words per question": round(info["average_query_tokens"], 1)})
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption("A relevance judgment says that a passage answers a question (score 1). FiQA lists only "
               "relevant passages, so every other passage counts as not relevant, including ones nobody checked.")

    _example(data_dir)

    with st.expander("Data quality notes"):
        st.markdown(f"- All {summary['empty_or_missing_titles']:,} passages have no title, so results show "
                    f"passage IDs.\n- {summary['empty_passages']} passages are empty. They keep their IDs and "
                    "simply never match.\n- Loading stops on duplicate IDs or judgments; there are none.")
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
        theme.section("What a judged example looks like", f"A real {split} question and one passage judged "
                                                         "relevant to it.")
        theme.query_banner(queries[qid], f"Query #{qid} · {sum(r > 0 for r in qrels[qid].values())} relevant "
                                         "passage(s)")
        pre = resources.lexical_preprocessor()
        text, terms = corpus[doc]["text"], query_terms(queries[qid], pre)
        theme.hit_card("", doc, highlight(text, terms, 600, pre), badges=(("judged relevant", "good"),),
                       relevant=True, full_html=highlight(text, terms, None, pre) if len(text) > 600 else None)
        return
