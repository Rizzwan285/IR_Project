"""Single-model search with a score explanation for every result."""
import streamlit as st
from src.ui import resources, theme
from src.ui.views import common


def demo_examples(output_dir):
    """Verified demonstration questions from the saved analysis first, then general examples."""
    analysis = resources.artifact(str(output_dir), "analysis_test.json")
    demo = [row["text"] for row in (analysis or {}).get("demo_queries", {}).values() if row]
    return tuple(dict.fromkeys([*demo[:3], *common.EXAMPLES]))[:7]


def back_to_presentation():
    if st.session_state.get("presentation_section") is not None and st.session_state.get("came_from_presentation"):
        def back():
            st.session_state["page"] = "Presentation"
            st.session_state["came_from_presentation"] = False
        st.button("Back to the presentation", icon=":material/arrow_back:", on_click=back)


def render(data_dir, output_dir):
    back_to_presentation()
    theme.page_header("Search", "Ask a personal-finance question. The chosen model ranks all 57,638 FiQA passages. "
                                "Highlighted words are query terms found in the passage.")
    active = common.query_controls("search", multi=False, default_models=("hybrid_weighted",),
                                   examples=demo_examples(output_dir))
    if not active:
        theme.score_help()
        return
    query, k, (name,) = active
    common.results_for(query, k, (name,))
    relevant = common.benchmark_note(query, data_dir)
    response, error = common.run(name, query, k, data_dir)
    if error:
        theme.model_heading(name)
        common.model_error(name, error)
        return
    theme.model_heading(name, f"{len(response.results)} passages · {response.latency_ms:,.0f} ms")
    theme.score_help()
    common.render_hits(response, query, snippet=600, relevant=relevant,
                       explain_with=resources.service(name, data_dir))
