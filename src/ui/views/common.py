"""Query controls, result rendering and score explanations shared by Search, Compare and the explorer."""
import pandas as pd
import streamlit as st
from src.ui import resources, theme
from src.ui.search_service import highlight, query_terms, term_overlap

EXAMPLES = (
    "Should I pay off my mortgage early or invest the money?",
    "How are stock options taxed when I exercise them?",
    "What happens to my 401k when I change jobs?",
    "Is it better to lease or buy a car?",
    "Why do companies buy back their own shares?",
)


def query_controls(prefix, *, multi, default_models, default_k=5, examples=EXAMPLES):
    """Example questions plus live search controls. Returns (query, k, models) or None.

    No st.form on purpose: inside a form, editing the question or switching the model changes
    nothing until "Search" is pressed, so old results stay on screen under a new question.
    """
    qkey = f"{prefix}_query"

    def use_example(choice):
        st.session_state[qkey] = choice

    theme.example_chips("Example questions", examples, f"{prefix}_example", use_example)
    query = st.text_input("Question (press Enter to search)", key=qkey,
                          placeholder="e.g. What is the difference between a Roth IRA and a traditional IRA?")
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        if multi:
            preset = f"{prefix}_models" in st.session_state
            models = st.pills("Models", theme.MODEL_ORDER, selection_mode="multi",
                              default=None if preset else list(default_models),
                              format_func=theme.label, key=f"{prefix}_models")
        else:
            models = theme.segmented("Model", theme.MODEL_ORDER, default=default_models[0],
                                     format_func=theme.label, key=f"{prefix}_models")
    with right:
        k = st.slider("Results per model", 1, 20, default_k, key=f"{prefix}_k")
    clicked = st.button("Search", type="primary", icon=":material/search:")
    chosen = [m for m in theme.MODEL_ORDER if m in (models or [])] if multi else ([models] if models else [])
    if not query.strip():
        if clicked:
            st.warning("Type a question first, or pick an example.")
        return None
    if not chosen:
        st.warning("Select at least one model.")
        return None
    return query.strip(), k, tuple(chosen)


def results_for(query, k, names):
    models = ", ".join(theme.label(n) for n in names)
    theme.html_block(f'<div class="fs-results-for">Top {k} for <b>"{theme.esc(query)}"</b> · {theme.esc(models)}</div>')


def benchmark_note(query, data_dir):
    """If the question is a judged FiQA question, return its relevant passage IDs and say so."""
    match = resources.benchmark_match(query, data_dir)
    if not match:
        return frozenset()
    split, qid, relevant = match
    theme.note(f"This is FiQA {split} question #{theme.esc(qid)}. Its {len(relevant)} judged relevant "
               f"passage{'s' * (len(relevant) != 1)} are marked in green.", "info")
    return frozenset(relevant)


def run(name, query, k, data_dir):
    """One model with isolated failure: an unavailable model never blocks the others."""
    try:
        return resources.service(name, data_dir).search(query, k), None
    except Exception as exc:  # surfaced in that model's column only
        return None, f"{type(exc).__name__}: {exc}"


def model_error(name, error):
    st.error(f"{theme.label(name)} is unavailable. {error}", icon=":material/error:")
    st.caption("Dense and hybrid retrieval need the MiniLM model files and the cached passage embeddings "
               "(see docs/NEW_MACHINE_SETUP.md). TF-IDF and BM25 need only the dataset.")


def breakdown_chips(hit):
    row = hit.breakdown
    if not row:
        return ()
    lex = f"#{row['lexical_rank']}" if row.get("lexical_rank") else "not retrieved"
    sem = f"#{row['semantic_rank']}" if row.get("semantic_rank") else "not retrieved"
    return (f"BM25 {lex}: <b>{row['lexical_contribution']:.3f}</b>",
            f"Dense {sem}: <b>{row['semantic_contribution']:.3f}</b>")


def render_hits(response, query, *, snippet, relevant=frozenset(), compact=False, show_overlap=True,
                explain_with=None):
    """Ranked passages. ``explain_with`` (a SearchService) adds a "Why this result?" expander per hit."""
    if not response.results:
        theme.note("No passage shares a word with this question, so lexical models return nothing. "
                   "Try Dense or a hybrid model, or rephrase.", "info")
        return
    pre = resources.lexical_preprocessor()
    terms = query_terms(query, pre)
    top = response.results[0].score
    for hit in response.results:
        badges = []
        if hit.document_id in relevant:
            badges.append(("judged relevant", "good"))
        if show_overlap and terms:
            matched = round(term_overlap(hit.passage, terms, pre) * len(terms))
            badges.append((f"{matched}/{len(terms)} query terms", ""))
        fraction = hit.score / top if top and top > 0 and hit.score >= 0 else None
        theme.hit_card(hit.rank, hit.document_id, highlight(hit.passage, terms, snippet, pre), score=hit.score,
                       score_fraction=fraction, bar_color=theme.color(response.model), badges=badges,
                       breakdown=breakdown_chips(hit) if compact else (), relevant=hit.document_id in relevant,
                       full_html=highlight(hit.passage, terms, None, pre) if len(hit.passage) > snippet else None)
        if explain_with is not None:
            with st.expander("Why this result?"):
                explanation(explain_with.explain(query, hit), hit)


# ----------------------------------------------------------------------------- score explanations
def _terms_table(detail, model):
    rows = detail["terms"]
    if model == "tfidf":
        frame = pd.DataFrame([{"Term": r["term"], "In passage (tf)": r["tf"], "IDF": r["idf"],
                               "Query weight": r["query_weight"], "Passage weight": r["doc_weight"],
                               "Contribution": r["contribution"]} for r in rows])
    else:
        frame = pd.DataFrame([{"Term": r["term"], "Times in query": r["query_count"], "In passage (tf)": r["tf"],
                               "Passages containing it (df)": r["df"], "IDF": r["idf"],
                               "Contribution": r["contribution"]} for r in rows])
    frame = frame.sort_values("Contribution", ascending=False)
    st.dataframe(frame, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.4f") for c in frame.columns
        if c in ("IDF", "Query weight", "Passage weight", "Contribution")})


def explanation(info, hit):
    model = info["model"]
    if model == "tfidf":
        st.markdown("Each query term contributes **query weight x passage weight**. The weights are TF-IDF "
                    "values scaled to unit length, so the contributions add up to the cosine similarity "
                    f"**{info['terms']['score']:.4f}**.")
        _terms_table(info["terms"], model)
        st.caption("Terms are shown after stopword removal and stemming, exactly as the index stores them.")
    elif model == "bm25":
        detail = info["terms"]
        st.markdown(f"BM25 adds one contribution per query term. Total **{detail['score']:.4f}**.")
        _terms_table(detail, model)
        st.caption(f"This passage has {detail['doc_length']} index terms; the average is {detail['avgdl']:.1f}. "
                   f"With b = {detail['b']}, passages longer than average are scored down a little. "
                   f"k1 = {detail['k1']} limits how much repeated words add.")
        st.latex(r"\text{contribution}(t)=\mathrm{IDF}(t)\cdot\frac{tf\,(k_1+1)}{tf+k_1\,(1-b+b\,|d|/\mathrm{avgdl})}")
    elif model == "dense":
        st.markdown(f"Cosine similarity between the question embedding and the passage embedding: "
                    f"**{info['score']:.4f}**.")
        st.caption("Each embedding has 384 numbers produced by the pretrained MiniLM encoder. They are not "
                   "individual words, so there is no per-word breakdown. Highlighted words only show lexical "
                   "overlap; Dense does not use them directly.")
    else:
        _fusion(info, hit)


def _fusion(info, hit):
    row = info["fusion"]
    bm25_color, dense_color = theme.color("bm25"), theme.color("dense")
    if row["method"] == "rrf":
        k = row["rrf_k"]
        st.markdown(f"Reciprocal Rank Fusion uses only positions: each list adds **1 / ({k} + rank)**. "
                    f"Total **{row['score']:.4f}**.")
        frame = pd.DataFrame([
            {"Component": "BM25", "Rank": row["lexical_rank"] or "not in top " + str(row["candidate_depth"]),
             "Contribution": row["lexical_contribution"]},
            {"Component": "Dense", "Rank": row["semantic_rank"] or "not in top " + str(row["candidate_depth"]),
             "Contribution": row["semantic_contribution"]}])
    else:
        a = row["alpha"]
        st.markdown(f"Weighted fusion: **{a} x normalized BM25 + {1 - a:.2f} x normalized Dense**. "
                    f"Total **{row['score']:.4f}**.")
        frame = pd.DataFrame([
            {"Component": "BM25", "Raw score": row["lexical_score"], "List min": row["lexical_min"],
             "List max": row["lexical_max"], "Normalized": row["lexical_normalized"] or 0.0, "Weight": a,
             "Contribution": row["lexical_contribution"]},
            {"Component": "Dense", "Raw score": row["semantic_score"], "List min": row["semantic_min"],
             "List max": row["semantic_max"], "Normalized": row["semantic_normalized"] or 0.0,
             "Weight": round(1 - a, 4), "Contribution": row["semantic_contribution"]}])
    st.dataframe(frame, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.4f") for c in frame.columns if c not in ("Component", "Rank")})
    theme.html_block(theme.stack_bar([(row["lexical_contribution"], bm25_color, "BM25"),
                                      (row["semantic_contribution"], dense_color, "Dense")])
                     + f'<div class="fs-legend">{theme.dot("bm25")} BM25 {row["lexical_contribution"]:.4f}'
                       f' &nbsp; {theme.dot("dense")} Dense {row["semantic_contribution"]:.4f}</div>')
    if row["method"] == "weighted":
        st.caption("Normalized = (raw - list min) / (list max - list min), computed over this question's "
                   f"candidate list (top {row['candidate_depth']} from each model). A passage missing from a "
                   "list gets 0 from that list.")
    else:
        st.caption(f"Each model proposes its top {row['candidate_depth']} passages. A passage missing from a "
                   "list gets nothing from it. Raw scores are never compared.")
    if info.get("terms"):
        st.markdown("**BM25 terms behind the lexical part**")
        _terms_table(info["terms"], "bm25")
