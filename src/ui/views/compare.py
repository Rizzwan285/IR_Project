"""Several models side by side on one question, plus how much their top results agree."""
import pandas as pd
import streamlit as st
from src.evaluation.analysis import jaccard
from src.ui import charts, theme
from src.ui.search_service import agreement
from src.ui.views import common
from src.ui.views.search import back_to_presentation, demo_examples


def render(data_dir, output_dir):
    back_to_presentation()
    theme.page_header("Compare models", "One question, several models. Each column is an independent ranking "
                                        "of the same passages.")
    active = common.query_controls("compare", multi=True, default_models=("bm25", "dense", "hybrid_weighted"),
                                   examples=demo_examples(output_dir))
    if not active:
        theme.score_help()
        return
    query, k, names = active
    common.results_for(query, k, names)
    relevant = common.benchmark_note(query, data_dir)
    results = {name: common.run(name, query, k, data_dir) for name in names}
    columns = st.columns(len(names), gap="medium")
    for name, column in zip(names, columns):
        response, error = results[name]
        with column:
            if error:
                theme.model_heading(name)
                common.model_error(name, error)
                continue
            found = sum(h.document_id in relevant for h in response.results)
            stat = (f"<b>{found}</b> judged relevant<br>" if relevant else "") + f"{response.latency_ms:,.0f} ms"
            theme.model_heading(name, stat)
            common.render_hits(response, query, snippet=280, relevant=relevant, compact=True,
                               show_overlap=len(names) <= 3)

    ok = [results[n][0] for n in names if results[n][0] is not None]
    if len(ok) < 2:
        return
    theme.section("Do the models agree?", f"Overlap of each pair's top {k}: 1 means the same passages, "
                                          "0 means none in common.")
    labels = [theme.label(r.model) for r in ok]
    ids = {theme.label(r.model): [h.document_id for h in r.results] for r in ok}
    matrix = pd.DataFrame({a: {b: jaccard(ids[a], ids[b]) for b in labels} for a in labels}).loc[labels, labels]
    rows = agreement(ok)
    everywhere = sum(1 for r in rows if r["found_by"] == len(ok))
    unique = sum(1 for r in rows if r["found_by"] == 1)
    theme.kpis([("distinct passages", f"{len(rows)}", "", False),
                ("found by every model", f"{everywhere}", "", False),
                ("found by one model only", f"{unique}", "", False)])
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.altair_chart(charts.heatmap(matrix, "Jaccard overlap", height=60 * len(labels) + 70), width="stretch")
    with right:
        table = pd.DataFrame([{"Passage": r["document_id"],
                               **{theme.label(r_.model): (f"#{r[r_.model]}" if r[r_.model] else "-") for r_ in ok},
                               "Models": r["found_by"]} for r in rows])
        st.dataframe(table, hide_index=True, width="stretch", height=min(38 * len(table) + 40, 330))
        st.caption("Rank of each passage in each model's list. A dash means the model did not return it.")
