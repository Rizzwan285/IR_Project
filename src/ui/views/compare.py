"""Side-by-side comparison of several models on one live question, plus their agreement."""
import pandas as pd
import streamlit as st
from src.evaluation.analysis import jaccard
from src.ui import charts, theme
from src.ui.search_service import agreement
from src.ui.views import common


def render(data_dir, output_dir):
    theme.page_header(
        "Live retrieval", "Compare models side by side",
        "Run one question through several models at once. Each model ranks the shared corpus independently; "
        "below the columns you can see how much their top results agree.")
    active = common.query_controls("compare", multi=True, default_models=("bm25", "dense", "hybrid_weighted"))
    theme.score_help()
    if not active:
        return
    query, k, names = active
    common.results_for(query, k, names)
    results = {name: common.run(name, query, k, data_dir) for name in names}
    columns = st.columns(len(names), gap="medium")
    for name, column in zip(names, columns):
        response, error = results[name]
        with column:
            if error:
                theme.model_heading(name)
                common.model_error(name, error)
                continue
            theme.model_heading(name, f"<b>{response.latency_ms:,.0f} ms</b>")
            common.render_hits(response, query, snippet=300, compact=True, show_overlap=len(names) <= 3)

    ok = [results[n][0] for n in names if results[n][0] is not None]
    if len(ok) < 2:
        return
    theme.section("How much do the models agree on this question?",
                  f"Overlap of each pair's top-{k} passages (Jaccard: shared ÷ union). Low agreement between "
                  "lexical and semantic models is exactly why fusing them can help.")
    labels = [theme.label(r.model) for r in ok]
    ids = {theme.label(r.model): [h.document_id for h in r.results] for r in ok}
    matrix = pd.DataFrame({a: {b: jaccard(ids[a], ids[b]) for b in labels} for a in labels}).loc[labels, labels]
    rows = agreement(ok)
    everywhere = sum(1 for r in rows if r["found_by"] == len(ok))
    unique = sum(1 for r in rows if r["found_by"] == 1)
    theme.kpis([("Distinct passages", f"{len(rows)}", f"across {len(ok)} models × top-{k}", False),
                ("Found by every model", f"{everywhere}", "consensus passages", True),
                ("Found by one model only", f"{unique}", "model-specific evidence", False)])
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.altair_chart(charts.heatmap(matrix, "Jaccard overlap", height=60 * len(labels) + 70), width="stretch")
        st.caption("Jaccard overlap of each pair's top-k: 1 = identical sets, 0 = nothing in common.")
    with right:
        table = pd.DataFrame([{"Passage": r["document_id"],
                               **{theme.label(r_.model): (f"#{r[r_.model]}" if r[r_.model] else "—") for r_ in ok},
                               "Models": r["found_by"]} for r in rows])
        st.dataframe(table, hide_index=True, width="stretch", height=min(38 * len(table) + 40, 330))
        st.caption("Rank of each passage in each model's list; — means that model did not return it in its top-k.")
