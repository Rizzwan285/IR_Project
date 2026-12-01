"""Visual style for the FinSearch interface: palette, CSS and small HTML helpers.

Styling only: no retrieval and no report parsing. One fixed light theme (.streamlit/config.toml),
plain surfaces, thin rules instead of shadows, and one colour per retrieval model. The model
colours match src/evaluation/visualizations.py so the app and the saved figures agree.
"""
import html
import re
import streamlit as st

from src.ui.report_service import MODEL_LABELS

MODEL_ORDER = ("tfidf", "bm25", "dense", "hybrid_rrf", "hybrid_weighted")
MODEL_COLORS = {"TF-IDF": "#257de0", "BM25": "#f47230", "Dense": "#00b894", "Hybrid RRF": "#6a4ce2",
                "Hybrid Weighted": "#e24d8b"}
MODEL_FAMILY = {"tfidf": "lexical", "bm25": "lexical", "dense": "semantic", "hybrid_rrf": "hybrid",
                "hybrid_weighted": "hybrid"}
MODEL_BLURBS = {
    "tfidf": "Word weights, cosine similarity",
    "bm25": "Word weights with saturation and length normalization",
    "dense": "MiniLM sentence embeddings, cosine similarity",
    "hybrid_rrf": "Combines BM25 and Dense ranks",
    "hybrid_weighted": "Combines normalized BM25 and Dense scores",
}

INK, MUTED, LINE, ACCENT = "#1F2A33", "#5B6872", "#DDE2E6", "#1F5F8B"
GOOD, GOOD_BG = "#1E7B45", "#EAF5EE"

CSS = """
<style>
:root {
  --fs-ink: #1F2A33; --fs-ink-2: #34414B; --fs-muted: #5B6872; --fs-faint: #8A959D;
  --fs-line: #DDE2E6; --fs-line-soft: #ECEFF1; --fs-surface: #F5F7F8; --fs-accent: #1F5F8B;
  --fs-good: #1E7B45; --fs-good-bg: #EAF5EE; --fs-mark: #FFE7A3;
}
.block-container { max-width: 1240px; padding-top: 2rem; padding-bottom: 4rem; }
h1, h2, h3, h4 { color: var(--fs-ink); letter-spacing: -0.01em; }
[data-testid="stHeader"] { background: transparent; }

/* sidebar */
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
.fs-brand { padding: 0.2rem 0 0.9rem 0; border-bottom: 1px solid var(--fs-line); margin-bottom: 0.4rem; }
.fs-brand-name { color: var(--fs-ink); font-weight: 700; font-size: 1.25rem; }
.fs-brand-sub { color: var(--fs-muted); font-size: 0.8rem; line-height: 1.4; }
.fs-side-label { color: var(--fs-muted); font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; margin: 1rem 0 0.35rem 0; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.05rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label { width: 100%; padding: 0.38rem 0.6rem; border-radius: 4px; margin: 0; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p { color: var(--fs-ink-2); font-size: 0.95rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: #E8ECEF; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) { background: #E1E8EE; box-shadow: inset 3px 0 0 var(--fs-accent); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color: var(--fs-ink); font-weight: 600; }
.fs-side-model { display: flex; align-items: center; gap: 0.5rem; padding: 0.12rem 0; font-size: 0.86rem; color: var(--fs-ink-2); }
.fs-side-model span.f { color: var(--fs-faint); font-size: 0.78rem; margin-left: auto; }
.fs-side-note { color: var(--fs-muted); font-size: 0.78rem; line-height: 1.45; }

/* headings */
.fs-title { font-size: 1.85rem; font-weight: 700; color: var(--fs-ink); line-height: 1.2; }
.fs-subtitle { font-size: 1rem; color: var(--fs-muted); margin: 0.3rem 0 1.2rem 0; max-width: 54rem; line-height: 1.5; }
.fs-section { margin: 1.6rem 0 0.6rem 0; }
.fs-section h3 { font-size: 1.2rem; font-weight: 650; margin: 0; padding: 0; color: var(--fs-ink); }
.fs-section p { color: var(--fs-muted); margin: 0.2rem 0 0 0; font-size: 0.93rem; }

/* compact statistics row */
.fs-stats { display: flex; flex-wrap: wrap; gap: 0.4rem 2.2rem; margin: 0.2rem 0 0.8rem 0; padding: 0.6rem 0;
  border-top: 1px solid var(--fs-line); border-bottom: 1px solid var(--fs-line); }
.fs-stat .v { color: var(--fs-ink); font-size: 1.35rem; font-weight: 650; line-height: 1.25; }
.fs-stat .l { color: var(--fs-muted); font-size: 0.8rem; }
.fs-stat.accent .v { color: var(--fs-accent); }

/* plain boxes */
.fs-card { border: 1px solid var(--fs-line); border-radius: 4px; padding: 0.85rem 1rem; height: 100%; background: #FFFFFF; }
.fs-card h4 { margin: 0 0 0.3rem 0; padding: 0; font-size: 1rem; font-weight: 650; color: var(--fs-ink); }
.fs-card p, .fs-card li { color: var(--fs-ink-2); font-size: 0.92rem; line-height: 1.5; margin: 0; }
.fs-card .muted { color: var(--fs-muted); }
.fs-note { border-left: 3px solid #D9A93B; background: #FBF6EA; color: #4E3D17; padding: 0.55rem 0.85rem;
  font-size: 0.88rem; line-height: 1.5; margin: 0.4rem 0 0.9rem 0; }
.fs-info { border-left: 3px solid var(--fs-accent); background: #EFF4F8; color: #203845; padding: 0.55rem 0.85rem;
  font-size: 0.88rem; line-height: 1.5; margin: 0.4rem 0 0.9rem 0; }

/* model heading in result columns */
.fs-model-head { display: flex; align-items: baseline; gap: 0.5rem; padding: 0 0 0.45rem 0;
  border-bottom: 2px solid var(--fs-line); margin-bottom: 0.4rem; }
.fs-dot { width: 0.7rem; height: 0.7rem; border-radius: 50%; flex: none; display: inline-block; }
.fs-model-name { font-weight: 650; font-size: 1.02rem; color: var(--fs-ink); }
.fs-model-note { font-size: 0.8rem; color: var(--fs-muted); }
.fs-model-stat { margin-left: auto; text-align: right; font-size: 0.8rem; color: var(--fs-muted); white-space: nowrap; }
.fs-model-stat b { color: var(--fs-ink); }

/* ranked passage */
.fs-hit { border-bottom: 1px solid var(--fs-line-soft); padding: 0.7rem 0 0.6rem 0.7rem; margin: 0; }
.fs-hit.relevant { border-left: 3px solid var(--fs-good); padding-left: 0.6rem; background: #FAFDFB; }
.fs-hit-head { display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; margin-bottom: 0.35rem; }
.fs-rank { font-weight: 700; color: var(--fs-ink); min-width: 1.6rem; font-size: 0.95rem; }
.fs-docid { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.8rem; color: var(--fs-muted); }
.fs-badge { font-size: 0.78rem; color: var(--fs-muted); }
.fs-badge.good { color: var(--fs-good); font-weight: 650; }
.fs-scorewrap { margin-left: auto; display: flex; align-items: center; gap: 0.5rem; }
.fs-scorebar { width: 4rem; height: 0.3rem; background: var(--fs-line-soft); overflow: hidden; }
.fs-scorebar > div { height: 100%; }
.fs-score { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.8rem; color: var(--fs-ink); }
.fs-passage { font-size: 0.93rem; line-height: 1.58; color: var(--fs-ink-2); overflow-wrap: anywhere; }
.fs-more summary { cursor: pointer; color: var(--fs-accent); font-size: 0.8rem; margin-top: 0.3rem; list-style: none; }
.fs-more summary::-webkit-details-marker { display: none; }
.fs-more[open] summary .closed, .fs-more:not([open]) summary .open { display: none; }
.fs-hit:has(.fs-more[open]) .fs-snippet { display: none; }
.fs-passage mark { background: var(--fs-mark); color: var(--fs-ink); padding: 0 0.1rem; }
.fs-breakdown { display: flex; flex-wrap: wrap; gap: 0.35rem 1rem; margin-top: 0.4rem; font-size: 0.8rem; color: var(--fs-muted); }
.fs-breakdown b { color: var(--fs-ink); }
.fs-results-for { margin: 0.3rem 0 0.6rem 0; color: var(--fs-muted); font-size: 0.9rem; }
.fs-results-for b { color: var(--fs-ink); }

/* query banner */
.fs-query { border-left: 3px solid var(--fs-accent); padding: 0.4rem 0 0.4rem 0.9rem; margin: 0.3rem 0 0.9rem 0; }
.fs-query .q { font-size: 1.15rem; font-weight: 650; color: var(--fs-ink); line-height: 1.4; }
.fs-query .m { color: var(--fs-muted); font-size: 0.84rem; margin-top: 0.15rem; }

/* contribution bar (weighted fusion and RRF breakdowns) */
.fs-stack { display: flex; height: 0.9rem; width: 100%; background: var(--fs-line-soft); margin: 0.25rem 0 0.2rem 0; }
.fs-stack > div { height: 100%; }
.fs-legend { font-size: 0.8rem; color: var(--fs-muted); }

/* presentation */
.fs-slide-title { font-size: 2.1rem; font-weight: 700; color: var(--fs-ink); line-height: 1.2; margin: 0.2rem 0 0.2rem 0; }
.fs-slide-kicker { font-size: 0.85rem; color: var(--fs-muted); letter-spacing: 0.04em; }
.fs-slide-lead { font-size: 1.2rem; color: var(--fs-ink-2); line-height: 1.5; max-width: 60rem; margin: 0.3rem 0 1rem 0; }
.fs-big { font-size: 1.12rem; line-height: 1.6; color: var(--fs-ink-2); }
.fs-big li { margin-bottom: 0.35rem; }
.fs-progress { height: 3px; background: var(--fs-line-soft); margin: 0.2rem 0 0.8rem 0; }
.fs-progress > div { height: 100%; background: var(--fs-accent); }
.fs-ranklist { border: 1px solid var(--fs-line); border-radius: 4px; padding: 0.5rem 0.75rem; background: #FFFFFF; }
.fs-ranklist .row { display: flex; gap: 0.6rem; padding: 0.22rem 0; font-size: 0.98rem; border-bottom: 1px solid var(--fs-line-soft); }
.fs-ranklist .row:last-child { border-bottom: none; }
.fs-ranklist .r { width: 1.6rem; color: var(--fs-muted); }
.fs-ranklist .rel { color: var(--fs-good); font-weight: 650; }
.fs-ranklist .s { margin-left: auto; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.88rem; color: var(--fs-muted); }
.fs-token { display: inline-block; padding: 0.1rem 0.4rem; margin: 0.12rem; border: 1px solid var(--fs-line);
  border-radius: 3px; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.9rem; background: #FFFFFF; }
.fs-token.drop { color: var(--fs-faint); text-decoration: line-through; background: var(--fs-surface); }
.fs-token.changed { border-color: #D9A93B; background: #FBF6EA; }

/* streamlit widgets */
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] { gap: 0; flex-wrap: wrap; row-gap: 0.3rem; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label {
  margin: 0 -1px 0 0; padding: 0.3rem 0.8rem; border: 1px solid var(--fs-line); background: #FFFFFF; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:first-child { border-radius: 4px 0 0 4px; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:last-child { border-radius: 0 4px 4px 0; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child { display: none; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label p { color: var(--fs-ink-2); font-size: 0.9rem; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) { background: #E1E8EE; border-color: #9FB3C2; z-index: 1; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p { color: var(--fs-ink); font-weight: 600; }
.stTabs [data-baseweb="tab-list"] { gap: 0.2rem; border-bottom: 1px solid var(--fs-line); }
.stTabs [data-baseweb="tab"] p { font-size: 0.94rem; }
[data-testid="stMain"] [data-testid="stExpander"] summary p { color: var(--fs-ink-2); font-size: 0.88rem; }
[data-testid="stGraphVizChart"] svg { max-width: 100%; height: auto; }
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text):
    """Escape for single-line HTML blocks: no markup, no markdown or LaTeX ($) interpretation."""
    return html.escape(str(text)).replace("$", "&#36;").replace("\n", " ")


def html_block(markup):
    # One line keeps the block a single HTML block for the markdown parser: a blank line inside
    # a passage would otherwise end the block and leak raw tags.
    st.markdown(re.sub(r"\s*\n\s*", " ", markup), unsafe_allow_html=True)


def label(name):
    return MODEL_LABELS.get(name, name)


def color(name):
    return MODEL_COLORS.get(label(name), "#8A959D")


def dot(name):
    return f'<span class="fs-dot" style="background:{color(name)}"></span>'


# ----------------------------------------------------------------------------- layout pieces
def sidebar_brand():
    st.sidebar.markdown('<div class="fs-brand"><div class="fs-brand-name">FinSearch</div>'
                        '<div class="fs-brand-sub">Financial passage retrieval on FiQA-2018<br>'
                        'DS5603 Information Retrieval</div></div>', unsafe_allow_html=True)


def sidebar_label(text):
    st.sidebar.markdown(f'<div class="fs-side-label">{esc(text)}</div>', unsafe_allow_html=True)


def sidebar_models():
    rows = "".join(f'<div class="fs-side-model">{dot(n)}<span>{label(n)}</span><span class="f">{MODEL_FAMILY[n]}</span></div>'
                   for n in MODEL_ORDER)
    st.sidebar.markdown(rows, unsafe_allow_html=True)


def page_header(title, subtitle=""):
    html_block(f'<div class="fs-title">{esc(title)}</div>'
               + (f'<div class="fs-subtitle">{subtitle}</div>' if subtitle else '<div style="height:0.8rem"></div>'))


def section(title, text=""):
    html_block(f'<div class="fs-section"><h3>{esc(title)}</h3>' + (f"<p>{text}</p>" if text else "") + "</div>")


def kpis(items):
    """items: (label, value, sub, accent?). Rendered as one compact row, not as tiles."""
    cells = "".join(f'<div class="fs-stat{" accent" if accent else ""}"><div class="v">{esc(v)}</div>'
                    f'<div class="l">{esc(l)}' + (f" · {s}" if s else "") + "</div></div>" for l, v, s, accent in items)
    html_block(f'<div class="fs-stats">{cells}</div>')


def card(title, body, extra_class=""):
    html_block(f'<div class="fs-card {extra_class}"><h4>{esc(title)}</h4><p>{body}</p></div>')


def note(text, kind="note"):
    html_block(f'<div class="fs-{kind}">{text}</div>')


def disclaimer():
    st.caption("FiQA passages are historical community answers. They are shown to demonstrate retrieval, "
               "not as financial advice.")


def model_heading(name, stat=""):
    html_block(f'<div class="fs-model-head">{dot(name)}<div><span class="fs-model-name">{label(name)}</span> '
               f'<span class="fs-model-note">{esc(MODEL_BLURBS.get(name, ""))}</span></div>'
               + (f'<div class="fs-model-stat">{stat}</div>' if stat else "") + "</div>")


def query_banner(text, meta):
    html_block(f'<div class="fs-query"><div class="q">{esc(text)}</div><div class="m">{meta}</div></div>')


def hit_card(rank, document_id, passage_html, *, score=None, score_fraction=None, bar_color=ACCENT,
             badges=(), breakdown=(), relevant=False, full_html=None):
    """One ranked passage. HTML arguments must already be escaped (see search_service.highlight)."""
    badge_html = "".join(f'<span class="fs-badge {cls}">{esc(text)}</span>' for text, cls in badges)
    score_html = ""
    if score is not None:
        bar = ""
        if score_fraction is not None:
            width = max(0.0, min(1.0, score_fraction)) * 100
            bar = f'<div class="fs-scorebar"><div style="width:{width:.0f}%;background:{bar_color}"></div></div>'
        score_html = f'<span class="fs-scorewrap">{bar}<span class="fs-score">{score:.4f}</span></span>'
    chips = "".join(f"<span>{c}</span>" for c in breakdown)
    html_block(
        f'<div class="fs-hit{" relevant" if relevant else ""}"><div class="fs-hit-head">'
        f'<span class="fs-rank">{rank}</span><span class="fs-docid">Passage {esc(document_id)}</span>{badge_html}'
        f'{score_html}</div><div class="fs-passage fs-snippet">{passage_html}</div>'
        + (f'<details class="fs-more"><summary><span class="closed">Show full passage</span>'
           f'<span class="open">Show less</span></summary><div class="fs-passage">{full_html}</div></details>'
           if full_html else "")
        + (f'<div class="fs-breakdown">{chips}</div>' if chips else "") + "</div>")


def score_help():
    st.caption("A score only orders passages within one model. It is not a probability, and different "
               "models use different scales.")


def segmented(label_text, options, *, default, key, format_func=str):
    """Single choice as a horizontal radio styled like a segmented control (never returns None)."""
    options = list(options)
    if st.session_state.get(key) in options:  # set elsewhere (e.g. a presentation demo button)
        return st.radio(label_text, options, horizontal=True, key=key, format_func=format_func)
    st.session_state.pop(key, None)
    return st.radio(label_text, options, index=options.index(default) if default in options else 0,
                    horizontal=True, key=key, format_func=format_func)


def example_chips(label_text, examples, key, on_pick):
    """Clickable example chips. Multi-select pills reset after each click, so they act as buttons."""
    def picked():
        chosen = st.session_state.get(key) or []
        st.session_state[key] = []
        if chosen:
            on_pick(chosen[-1])

    st.pills(label_text, examples, selection_mode="multi", key=key, on_change=picked)


def stack_bar(parts):
    """parts: [(value, colour, label)] as one horizontal bar whose segments add up to the total."""
    total = sum(max(v, 0) for v, _, _ in parts) or 1.0
    cells = "".join(f'<div style="width:{max(v, 0) / total * 100:.1f}%;background:{c}" title="{esc(l)}"></div>'
                    for v, c, l in parts)
    return f'<div class="fs-stack">{cells}</div>'
