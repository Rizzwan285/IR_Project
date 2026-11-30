"""Presentation chrome for the FinSearch interface: palette, CSS and small HTML components.

Styling only — no retrieval, no report parsing. The interface uses ONE fixed light theme
(.streamlit/config.toml sets base = "light"), so every colour below is chosen for those
exact surfaces and nothing switches on the operating system's dark-mode preference.

Model colours are a validated categorical palette (fixed order, CVD-checked); they are
shared with src/evaluation/visualizations.py so the app, saved figures and slides agree.
Text never wears a series colour: a coloured dot or bar beside it carries identity.
"""
import html
import re
import streamlit as st

from src.ui.report_service import MODEL_LABELS

MODEL_ORDER = ("tfidf", "bm25", "dense", "hybrid_rrf", "hybrid_weighted")
MODEL_COLORS = {"TF-IDF": "#257de0", "BM25": "#f47230", "Dense": "#00b894", "Hybrid RRF": "#6a4ce2",
                "Hybrid Weighted": "#e24d8b"}
MODEL_FAMILY = {"tfidf": "Lexical", "bm25": "Lexical", "dense": "Semantic", "hybrid_rrf": "Hybrid",
                "hybrid_weighted": "Hybrid"}
MODEL_BLURBS = {
    "tfidf": "Sparse vectors · cosine over TF-IDF weights",
    "bm25": "Probabilistic · Okapi BM25 term saturation and length normalisation",
    "dense": "Neural · exact cosine over pretrained MiniLM sentence embeddings",
    "hybrid_rrf": "Fusion · reciprocal rank fusion of BM25 and Dense candidate ranks",
    "hybrid_weighted": "Fusion · min-max normalised BM25 + Dense scores, weight tuned on dev",
}

INK, MUTED, LINE, ACCENT = "#13293D", "#556B7D", "#D9E2E9", "#0E7C74"
GOOD, GOOD_BG = "#137A3E", "#E7F6EC"

CSS = """
<style>
:root {
  --fs-ink: #13293D; --fs-ink-2: #2B4256; --fs-muted: #556B7D; --fs-faint: #8496A5;
  --fs-line: #D9E2E9; --fs-line-soft: #E7EDF2; --fs-card: #FFFFFF; --fs-surface: #F6F8FA;
  --fs-accent: #0E7C74; --fs-accent-soft: #E3F3F1; --fs-navy: #0C2233; --fs-gold: #C8962E;
  --fs-good: #137A3E; --fs-good-bg: #E7F6EC; --fs-mark: #FFE9A8;
}
.block-container { max-width: 1320px; padding-top: 2.2rem; padding-bottom: 4rem; }
h1, h2, h3, h4 { color: var(--fs-ink); letter-spacing: -0.02em; }
[data-testid="stHeader"] { background: transparent; }

/* ---------- sidebar: brand + navigation ---------- */
section[data-testid="stSidebar"] { border-right: none; }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
.fs-brand { display: flex; align-items: center; gap: 0.7rem; padding: 0.4rem 0 1.1rem 0; }
.fs-logo {
  width: 2.5rem; height: 2.5rem; border-radius: 0.7rem; display: grid; place-items: center;
  background: linear-gradient(135deg, #3CC5B5 0%, #1E7FB8 100%); color: #FFFFFF;
  font-weight: 800; font-size: 1.05rem; letter-spacing: -0.04em;
  box-shadow: 0 6px 16px rgba(30, 127, 184, 0.35);
}
.fs-brand-name { color: #FFFFFF; font-weight: 750; font-size: 1.22rem; line-height: 1.1; }
.fs-brand-sub { color: #8FB0C4; font-size: 0.74rem; letter-spacing: 0.04em; }
.fs-side-label {
  color: #7FA1B6; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.14em;
  text-transform: uppercase; margin: 1.1rem 0 0.45rem 0;
}
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.15rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
  width: 100%; padding: 0.5rem 0.75rem; border-radius: 0.55rem; margin: 0;
  transition: background 120ms ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p { color: #C9D8E3; font-size: 0.95rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: rgba(255,255,255,0.06); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: rgba(60, 197, 181, 0.16); box-shadow: inset 3px 0 0 #3CC5B5;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color: #FFFFFF; font-weight: 650; }
.fs-side-model { display: flex; align-items: center; gap: 0.55rem; padding: 0.22rem 0; }
.fs-side-model span.n { color: #E6EEF4; font-size: 0.86rem; font-weight: 600; }
.fs-side-model span.f { color: #7FA1B6; font-size: 0.74rem; margin-left: auto; }
.fs-side-note { color: #8FB0C4; font-size: 0.76rem; line-height: 1.45; }

/* ---------- page header & hero ---------- */
.fs-eyebrow {
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.16em; text-transform: uppercase;
  color: var(--fs-accent); margin-bottom: 0.3rem;
}
.fs-title { font-size: 2.05rem; font-weight: 760; color: var(--fs-ink); letter-spacing: -0.03em; line-height: 1.15; }
.fs-subtitle { font-size: 1.02rem; color: var(--fs-muted); margin: 0.35rem 0 1.3rem 0; max-width: 62rem; line-height: 1.55; }
.fs-hero {
  border-radius: 1.1rem; padding: 2.2rem 2.4rem 2rem 2.4rem; margin-bottom: 1.4rem; position: relative; overflow: hidden;
  background: radial-gradient(1200px 400px at 85% -20%, rgba(60,197,181,0.35), transparent 60%),
              linear-gradient(120deg, #0C2233 0%, #12394F 55%, #0E5E63 100%);
  box-shadow: 0 14px 40px rgba(12, 34, 51, 0.22);
}
.fs-hero .fs-eyebrow { color: #7FE0D3; }
.fs-hero h1 { color: #FFFFFF !important; font-size: 2.9rem; font-weight: 800; letter-spacing: -0.04em; margin: 0 0 0.35rem 0; padding: 0; }
.fs-hero p { color: #CFE0EA; font-size: 1.1rem; line-height: 1.55; max-width: 52rem; margin: 0; }
.fs-hero-chips { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1.25rem; }
.fs-hero-chip {
  color: #E8F3F8; background: rgba(255,255,255,0.09); border: 1px solid rgba(255,255,255,0.18);
  padding: 0.28rem 0.75rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
}

/* ---------- section heading ---------- */
.fs-section { margin: 1.9rem 0 0.8rem 0; }
.fs-section h3 { font-size: 1.28rem; font-weight: 720; margin: 0; padding: 0; color: var(--fs-ink); }
.fs-section p { color: var(--fs-muted); margin: 0.25rem 0 0 0; font-size: 0.93rem; }

/* ---------- KPI tiles ---------- */
.fs-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 0.85rem; margin: 0.4rem 0 0.6rem 0; }
.fs-kpi {
  background: var(--fs-card); border: 1px solid var(--fs-line); border-radius: 0.9rem;
  padding: 1rem 1.15rem; box-shadow: 0 1px 2px rgba(19,41,61,0.04);
}
.fs-kpi .l { color: var(--fs-muted); font-size: 0.78rem; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase; }
.fs-kpi .v { color: var(--fs-ink); font-size: 1.85rem; font-weight: 780; letter-spacing: -0.03em; line-height: 1.2; margin-top: 0.2rem; }
.fs-kpi .s { color: var(--fs-muted); font-size: 0.82rem; margin-top: 0.15rem; }
.fs-kpi.accent { border-color: #9ED8D0; background: linear-gradient(180deg, #F2FBF9 0%, #FFFFFF 100%); }

/* ---------- generic cards ---------- */
.fs-card {
  background: var(--fs-card); border: 1px solid var(--fs-line); border-radius: 0.9rem;
  padding: 1.1rem 1.25rem; box-shadow: 0 1px 2px rgba(19,41,61,0.04); height: 100%;
}
.fs-card h4 { margin: 0 0 0.35rem 0; padding: 0; font-size: 1.02rem; font-weight: 700; color: var(--fs-ink); }
.fs-card p, .fs-card li { color: var(--fs-ink-2); font-size: 0.92rem; line-height: 1.55; margin: 0; }
.fs-card .muted { color: var(--fs-muted); }
.fs-card-icon { font-size: 1.35rem; margin-bottom: 0.35rem; }
.fs-finding { border-left: 4px solid var(--fs-accent); }
.fs-finding .big { font-size: 1.45rem; font-weight: 780; color: var(--fs-ink); letter-spacing: -0.02em; }

/* ---------- notes ---------- */
.fs-note {
  border: 1px solid #F0DDB0; background: #FFF9EA; color: #5C4515; border-radius: 0.7rem;
  padding: 0.65rem 0.95rem; font-size: 0.86rem; line-height: 1.5; margin: 0.4rem 0 1rem 0;
}
.fs-info {
  border: 1px solid #CFE3EE; background: #F1F8FC; color: #1D4459; border-radius: 0.7rem;
  padding: 0.65rem 0.95rem; font-size: 0.86rem; line-height: 1.5; margin: 0.4rem 0 1rem 0;
}

/* ---------- model column header ---------- */
.fs-model-head {
  display: flex; align-items: center; gap: 0.6rem; background: var(--fs-card);
  border: 1px solid var(--fs-line); border-radius: 0.8rem; padding: 0.7rem 0.9rem; margin-bottom: 0.7rem;
}
.fs-dot { width: 0.8rem; height: 0.8rem; border-radius: 50%; flex: none; display: inline-block; }
.fs-swatch { width: 0.35rem; align-self: stretch; border-radius: 0.3rem; flex: none; }
.fs-model-name { font-weight: 720; font-size: 1.02rem; color: var(--fs-ink); line-height: 1.2; }
.fs-model-note { font-size: 0.76rem; color: var(--fs-muted); line-height: 1.35; }
.fs-model-stat { margin-left: auto; text-align: right; font-size: 0.76rem; color: var(--fs-muted); white-space: nowrap; }
.fs-model-stat b { color: var(--fs-ink); font-size: 0.92rem; }

/* ---------- ranked passage card ---------- */
.fs-hit {
  background: var(--fs-card); border: 1px solid var(--fs-line); border-radius: 0.85rem;
  padding: 0.85rem 1rem 0.9rem 1rem; margin-bottom: 0.65rem; box-shadow: 0 1px 2px rgba(19,41,61,0.04);
}
.fs-hit.relevant { border-color: #9BD3AF; box-shadow: inset 4px 0 0 var(--fs-good), 0 1px 2px rgba(19,41,61,0.04); }
.fs-hit-head { display: flex; align-items: center; gap: 0.55rem; flex-wrap: wrap; margin-bottom: 0.5rem; }
.fs-rank {
  display: inline-flex; align-items: center; justify-content: center; min-width: 1.75rem; height: 1.75rem;
  border-radius: 0.5rem; background: var(--fs-navy); color: #FFFFFF; font-size: 0.82rem; font-weight: 750;
}
.fs-docid { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size: 0.8rem; color: var(--fs-muted); }
.fs-badge {
  display: inline-flex; align-items: center; gap: 0.25rem; font-size: 0.72rem; font-weight: 700;
  padding: 0.14rem 0.5rem; border-radius: 999px; border: 1px solid var(--fs-line); color: var(--fs-ink-2); background: #F4F7F9;
}
.fs-badge.good { color: var(--fs-good); background: var(--fs-good-bg); border-color: #B8E2C6; }
.fs-badge.shared { color: #4B3A8F; background: #F0ECFC; border-color: #D8CFF6; }
.fs-scorewrap { margin-left: auto; display: flex; align-items: center; gap: 0.5rem; }
.fs-scorebar { width: 4.5rem; height: 0.38rem; border-radius: 999px; background: var(--fs-line-soft); overflow: hidden; }
.fs-scorebar > div { height: 100%; border-radius: 999px; }
.fs-score { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.78rem; color: var(--fs-ink); }
.fs-passage { font-size: 0.93rem; line-height: 1.6; color: var(--fs-ink-2); overflow-wrap: anywhere; }
.fs-more summary {
  cursor: pointer; color: var(--fs-accent); font-size: 0.8rem; font-weight: 650; margin-top: 0.45rem;
  list-style: none; display: inline-flex; align-items: center; gap: 0.3rem;
}
.fs-more summary::-webkit-details-marker { display: none; }
.fs-more summary::before { content: "▸"; transition: transform 120ms ease; }
.fs-more[open] summary::before { transform: rotate(90deg); }
.fs-more[open] summary .closed, .fs-more:not([open]) summary .open { display: none; }
.fs-hit:has(.fs-more[open]) .fs-snippet { display: none; }
.fs-passage mark { background: var(--fs-mark); color: var(--fs-ink); padding: 0 0.12rem; border-radius: 0.2rem; }
.fs-breakdown { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.6rem; }
.fs-chip {
  font-size: 0.74rem; color: var(--fs-ink-2); background: var(--fs-surface); border: 1px solid var(--fs-line-soft);
  padding: 0.18rem 0.55rem; border-radius: 0.45rem; font-family: ui-monospace, Menlo, Consolas, monospace;
}
.fs-chip b { font-family: inherit; color: var(--fs-ink); }

.fs-results-for {
  margin: 0.4rem 0 0.7rem 0; padding: 0.55rem 0.9rem; border-radius: 0.6rem; background: #EAF4F3;
  border: 1px solid #C4E4E0; color: var(--fs-ink-2); font-size: 0.9rem;
}
.fs-results-for b { color: var(--fs-ink); }

/* ---------- query panel ---------- */
.fs-query {
  background: var(--fs-card); border: 1px solid var(--fs-line); border-radius: 0.9rem; padding: 1rem 1.2rem;
  margin: 0.2rem 0 1rem 0; box-shadow: 0 1px 2px rgba(19,41,61,0.04);
}
.fs-query .q { font-size: 1.18rem; font-weight: 700; color: var(--fs-ink); line-height: 1.4; }
.fs-query .m { color: var(--fs-muted); font-size: 0.84rem; margin-top: 0.3rem; }

/* ---------- formulas / methods ---------- */
.fs-formula-label { color: var(--fs-muted); font-size: 0.78rem; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase; margin-top: 0.6rem; }
.fs-pros { display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; margin-top: 0.6rem; }
.fs-pros div { font-size: 0.88rem; color: var(--fs-ink-2); line-height: 1.5; }
.fs-pros b { display: block; font-size: 0.74rem; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.15rem; }

/* ---------- main-area horizontal radios rendered as segmented controls ---------- */
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] { gap: 0; flex-wrap: wrap; row-gap: 0.35rem; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label {
  margin: 0 -1px 0 0; padding: 0.36rem 0.9rem; border: 1px solid var(--fs-line); background: var(--fs-card);
  position: relative; transition: background 120ms ease;
}
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:first-child { border-radius: 0.55rem 0 0 0.55rem; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:last-child { border-radius: 0 0.55rem 0.55rem 0; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child { display: none; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label p { color: var(--fs-ink-2); font-size: 0.9rem; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover { background: #F1F6F9; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
  background: var(--fs-accent-soft); border-color: #7CC7BE; z-index: 1;
}
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p { color: #0B5F59; font-weight: 650; }

/* ---------- streamlit widgets ---------- */
[data-testid="stMetric"] {
  background: var(--fs-card); border: 1px solid var(--fs-line); border-radius: 0.9rem; padding: 0.85rem 1rem;
}
[data-testid="stMetricLabel"] p { color: var(--fs-muted); font-weight: 600; }
[data-testid="stMetricValue"] { color: var(--fs-ink); }
.stTabs [data-baseweb="tab-list"] { gap: 0.3rem; border-bottom: 1px solid var(--fs-line); }
.stTabs [data-baseweb="tab"] { padding: 0.55rem 0.9rem; border-radius: 0.55rem 0.55rem 0 0; }
.stTabs [data-baseweb="tab"] p { font-weight: 620; font-size: 0.94rem; }
[data-testid="stMain"] [data-testid="stExpander"] details { background: var(--fs-card); border-radius: 0.7rem; }
[data-testid="stMain"] [data-testid="stExpander"] summary p { color: var(--fs-ink-2); font-size: 0.86rem; }
[data-testid="stForm"] { background: var(--fs-card); border-radius: 0.9rem; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"] { font-weight: 650; }
[data-testid="stVegaLiteChart"] { background: var(--fs-card); border: 1px solid var(--fs-line); border-radius: 0.9rem; padding: 0.6rem 0.4rem 0.2rem 0.4rem; }
[data-testid="stGraphVizChart"] { background: var(--fs-card); border: 1px solid var(--fs-line); border-radius: 0.9rem; padding: 0.8rem; }
[data-testid="stGraphVizChart"] svg { max-width: 100%; height: auto; }
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text):
    """Escape for single-line HTML blocks: no markup, no markdown/LaTeX ($) interpretation."""
    return html.escape(str(text)).replace("$", "&#36;").replace("\n", " ")


def html_block(markup):
    # Collapsing to one line keeps the block a single HTML block for the markdown parser:
    # a blank line inside a passage would otherwise end the block and leak raw tags.
    st.markdown(re.sub(r"\s*\n\s*", " ", markup), unsafe_allow_html=True)


def label(name):
    return MODEL_LABELS.get(name, name)


def color(name):
    return MODEL_COLORS.get(label(name), "#8496A5")


# ----------------------------------------------------------------------------- layout pieces
def sidebar_brand():
    st.sidebar.markdown(
        '<div class="fs-brand"><div class="fs-logo">FS</div><div><div class="fs-brand-name">FinSearch</div>'
        '<div class="fs-brand-sub">DS5603 · Information Retrieval</div></div></div>', unsafe_allow_html=True)


def sidebar_label(text):
    st.sidebar.markdown(f'<div class="fs-side-label">{esc(text)}</div>', unsafe_allow_html=True)


def sidebar_models():
    rows = "".join(
        f'<div class="fs-side-model"><span class="fs-dot" style="background:{color(n)}"></span>'
        f'<span class="n">{label(n)}</span><span class="f">{MODEL_FAMILY[n]}</span></div>' for n in MODEL_ORDER)
    st.sidebar.markdown(rows, unsafe_allow_html=True)


def page_header(eyebrow, title, subtitle=""):
    html_block(f'<div class="fs-eyebrow">{esc(eyebrow)}</div><div class="fs-title">{esc(title)}</div>'
               + (f'<div class="fs-subtitle">{subtitle}</div>' if subtitle else '<div style="height:1rem"></div>'))


def hero(eyebrow, title, text, chips=()):
    chip_html = "".join(f'<span class="fs-hero-chip">{esc(c)}</span>' for c in chips)
    html_block(f'<div class="fs-hero"><div class="fs-eyebrow">{esc(eyebrow)}</div><h1>{esc(title)}</h1>'
               f'<p>{text}</p><div class="fs-hero-chips">{chip_html}</div></div>')


def section(title, text=""):
    html_block(f'<div class="fs-section"><h3>{esc(title)}</h3>' + (f"<p>{text}</p>" if text else "") + "</div>")


def kpis(items):
    """items: (label, value, sub, accent?)"""
    cells = "".join(
        f'<div class="fs-kpi{" accent" if accent else ""}"><div class="l">{esc(l)}</div>'
        f'<div class="v">{esc(v)}</div><div class="s">{s}</div></div>' for l, v, s, accent in items)
    html_block(f'<div class="fs-kpis">{cells}</div>')


def card(title, body, icon="", extra_class=""):
    html_block(f'<div class="fs-card {extra_class}">' + (f'<div class="fs-card-icon">{icon}</div>' if icon else "")
               + f"<h4>{esc(title)}</h4><p>{body}</p></div>")


def note(text, kind="note"):
    html_block(f'<div class="fs-{kind}">{text}</div>')


def disclaimer():
    note("<b>Not financial advice.</b> FiQA is historical community Q&amp;A text. Passages are unverified, may "
         "be outdated, and are shown only to demonstrate retrieval behaviour.")


def model_heading(name, stat=""):
    html_block(f'<div class="fs-model-head"><span class="fs-swatch" style="background:{color(name)}"></span>'
               f'<div><div class="fs-model-name">{label(name)}</div>'
               f'<div class="fs-model-note">{esc(MODEL_BLURBS.get(name, ""))}</div></div>'
               + (f'<div class="fs-model-stat">{stat}</div>' if stat else "") + "</div>")


def query_banner(text, meta):
    html_block(f'<div class="fs-query"><div class="q">“{esc(text)}”</div><div class="m">{meta}</div></div>')


def hit_card(rank, document_id, passage_html, *, score=None, score_fraction=None, bar_color=ACCENT,
             badges=(), breakdown=(), relevant=False, full_html=None):
    """One ranked passage. HTML arguments must already be escaped (see search_service.highlight).

    ``full_html`` adds an inline "Read full passage" toggle that swaps the snippet for the full text.
    """
    badge_html = "".join(f'<span class="fs-badge {cls}">{esc(text)}</span>' for text, cls in badges)
    score_html = ""
    if score is not None:
        bar = ""
        if score_fraction is not None:
            width = max(0.0, min(1.0, score_fraction)) * 100
            bar = f'<div class="fs-scorebar"><div style="width:{width:.0f}%;background:{bar_color}"></div></div>'
        score_html = f'<span class="fs-scorewrap">{bar}<span class="fs-score">{score:.4f}</span></span>'
    chips = "".join(f'<span class="fs-chip">{c}</span>' for c in breakdown)
    html_block(
        f'<div class="fs-hit{" relevant" if relevant else ""}"><div class="fs-hit-head">'
        f'<span class="fs-rank">{rank}</span><span class="fs-docid">Passage {esc(document_id)}</span>{badge_html}'
        f'{score_html}</div><div class="fs-passage fs-snippet">{passage_html}</div>'
        + (f'<details class="fs-more"><summary><span class="closed">Read full passage</span>'
           f'<span class="open">Show less</span></summary><div class="fs-passage">{full_html}</div></details>'
           if full_html else "")
        + (f'<div class="fs-breakdown">{chips}</div>' if chips else "") + "</div>")


def score_help():
    st.caption("Scores rank passages **within one model only** — they are not probabilities, not comparable "
               "across models, and not accuracy. A live question has no relevance judgments, so its accuracy "
               "cannot be measured; use the **Query explorer** to see judged test questions. *Key terms* = the "
               "question's words other than common stopwords (what, is, the…); TF-IDF and BM25 still score those "
               "common words, just with very low weight.")


def segmented(label_text, options, *, default, key, format_func=str):
    """Single choice as a horizontal radio styled like a segmented control (never returns None)."""
    options = list(options)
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
