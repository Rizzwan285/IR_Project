"""Query controls and result rendering shared by the Search and Compare pages."""
import streamlit as st
from src.ui import resources, theme
from src.ui.search_service import highlight, query_terms, term_overlap

EXAMPLES = (
    "Is it smart to clear my home loan early?",
    "Should I pay off my mortgage early or invest the money?",
    "How are stock options taxed when I exercise them?",
    "What happens to my 401k when I change jobs?",
    "Is it better to lease or buy a car?",
    "Why do companies buy back their own shares?",
    "How can I start investing with very little money?",
)


def query_controls(prefix, *, multi, default_models, default_k=5):
    """Example chips + live search controls. Returns (query, k, models) or None.

    No st.form on purpose: inside a form, editing the question or switching the model changes
    nothing until "Search" is pressed, so old results stay on screen under a new question.
    Here every committed change (Enter, example chip, model, slider) re-runs the search, so the
    results always belong to exactly the controls the audience can see.
    """
    qkey = f"{prefix}_query"

    def use_example(choice):
        st.session_state[qkey] = choice

    theme.example_chips("Try an example question", EXAMPLES, f"{prefix}_example", use_example)
    with st.container(border=True):
        query = st.text_input("Your financial question — press Enter to search", key=qkey,
                              placeholder="e.g. What is the difference between a Roth IRA and a traditional IRA?")
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        with left:
            if multi:
                models = st.pills("Models to compare", theme.MODEL_ORDER, selection_mode="multi",
                                  default=list(default_models), format_func=theme.label, key=f"{prefix}_models")
            else:
                models = theme.segmented("Retrieval model", theme.MODEL_ORDER, default=default_models[0],
                                         format_func=theme.label, key=f"{prefix}_models")
        with right:
            k = st.slider("Passages per model", 1, 20, default_k, key=f"{prefix}_k")
        clicked = st.button("Search passages", type="primary", icon=":material/search:")
    chosen = [m for m in theme.MODEL_ORDER if m in (models or [])] if multi else ([models] if models else [])
    if not query.strip():
        if clicked:
            st.warning("Type a financial question first — or pick one of the examples above.")
        return None
    if not chosen:
        st.warning("Select at least one retrieval model.")
        return None
    return query.strip(), k, tuple(chosen)


def results_for(query, k, names):
    """States exactly which question and models the results below belong to."""
    models = ", ".join(theme.label(n) for n in names)
    theme.html_block(f'<div class="fs-results-for">Top {k} for <b>“{theme.esc(query)}”</b> · {theme.esc(models)}</div>')


def run(name, query, k, data_dir):
    """One model with isolated failure: an unavailable model never blocks the others."""
    try:
        return resources.service(name, data_dir).search(query, k), None
    except Exception as exc:  # surfaced in that model's column only
        return None, f"{type(exc).__name__}: {exc}"


def model_error(name, error):
    st.error(f"**{theme.label(name)} is unavailable.** {error}", icon=":material/error:")
    st.caption("Dense and hybrid retrieval need the pretrained MiniLM checkpoint (network access on first use) and "
               "an embedding pass over the corpus. TF-IDF and BM25 need only the local dataset.")


def breakdown_chips(hit):
    row = hit.breakdown
    if not row:
        return ()
    lex = f"#{row['lexical_rank']}" if row.get("lexical_rank") else "not in top-100"
    sem = f"#{row['semantic_rank']}" if row.get("semantic_rank") else "not in top-100"
    return (f"BM25 {lex} → <b>{row['lexical_contribution']:.3f}</b>",
            f"Dense {sem} → <b>{row['semantic_contribution']:.3f}</b>")


def render_hits(response, query, *, snippet, relevant=frozenset(), compact=False, show_overlap=True):
    if not response.results:
        theme.note("No passages matched. None of the question's words occur in the collection — lexical models "
                   "need shared vocabulary. Try the Dense or Hybrid models, or rephrase.", "info")
        return
    terms = query_terms(query)
    top = response.results[0].score
    for hit in response.results:
        badges = []
        if hit.document_id in relevant:
            badges.append(("✓ Judged relevant", "good"))
        if show_overlap and terms:
            matched = round(term_overlap(hit.passage, terms) * len(terms))
            badges.append((f"{matched}/{len(terms)} key terms", ""))
        fraction = hit.score / top if top and top > 0 and hit.score >= 0 else None
        theme.hit_card(hit.rank, hit.document_id, highlight(hit.passage, terms, snippet), score=hit.score,
                       score_fraction=fraction, bar_color=theme.color(response.model), badges=badges,
                       breakdown=breakdown_chips(hit), relevant=hit.document_id in relevant,
                       full_html=highlight(hit.passage, terms) if len(hit.passage) > snippet else None)
