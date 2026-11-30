"""Single-model search."""
from src.ui import theme
from src.ui.views import common


def render(data_dir, output_dir):
    theme.page_header(
        "Live retrieval", "Search the FiQA collection",
        "Ask any personal-finance question. The chosen model ranks all 57,638 answer passages; words shared "
        "with your question are <mark style='background:#FFE9A8;padding:0 .15rem;border-radius:.2rem'>highlighted</mark>, "
        "so you can see when a model matches on meaning rather than on vocabulary.")
    active = common.query_controls("search", multi=False, default_models=("hybrid_weighted",))
    theme.score_help()
    if not active:
        return
    query, k, (name,) = active
    common.results_for(query, k, (name,))
    response, error = common.run(name, query, k, data_dir)
    if error:
        theme.model_heading(name)
        common.model_error(name, error)
        return
    theme.model_heading(name, f"<b>{len(response.results)}</b> passages<br><b>{response.latency_ms:,.0f} ms</b> query time")
    if name.startswith("hybrid"):
        theme.note("Each card shows how the fused score was assembled: the passage's rank in the BM25 and Dense "
                   "candidate lists and the share each component contributed.", "info")
    common.render_hits(response, query, snippet=650)
