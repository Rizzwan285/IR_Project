"""Visual style for the FinSearch interface: palette, CSS and small HTML helpers.

Styling only: no retrieval and no report parsing. One fixed light theme (.streamlit/config.toml) with a
navy sidebar. Colour carries meaning: one colour per retrieval model (result columns, rank badges, the
five-bar logo and stripe), and brand colours for page groups (indigo live search, teal evaluation, gold
demo). The model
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

INK, MUTED, LINE = "#18213A", "#56617A", "#DFE3EC"
NAVY = "#141E44"       # sidebar and hero
PRIMARY = "#3346C2"    # brand indigo: buttons, links, active states
TEAL = "#0D7F95"       # evaluation
GOLD = "#D99A1E"       # demo, highlights
PLUM = "#8A3F8F"
ACCENT = PRIMARY
GOOD, GOOD_BG = "#1B7F4B", "#ECF8F1"
BRAND_SEQUENCE = (PRIMARY, TEAL, GOLD, PLUM)


def tint(hex_color, alpha):
    """rgba() string of a hex colour at the given opacity (for soft backgrounds)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def shade(hex_color, amount=0.3):
    """The colour mixed with black: readable text in the same hue on a white or tinted background."""
    h = hex_color.lstrip("#")
    r, g, b = (int(int(h[i:i + 2], 16) * (1 - amount)) for i in (0, 2, 4))
    return f"#{r:02x}{g:02x}{b:02x}"


def _stripe():
    return "".join(f'<span style="background:{MODEL_COLORS[label(m)]}"></span>' for m in MODEL_ORDER)


CSS = """
<style>
:root {
  --fs-ink: #18213A; --fs-ink-2: #2E3850; --fs-muted: #56617A; --fs-faint: #8A93A8;
  --fs-line: #DFE3EC; --fs-line-soft: #EDF0F5; --fs-surface: #F6F7FB; --fs-accent: #3346C2;
  --fs-accent-soft: #EEF0FC; --fs-navy: #141E44; --fs-teal: #0D7F95; --fs-gold: #D99A1E;
  --fs-good: #1B7F4B; --fs-good-bg: #ECF8F1; --fs-mark: #FFE59A;
}
.block-container { max-width: 1260px; padding-top: 1.6rem; padding-bottom: 4rem; }
h1, h2, h3, h4 { color: var(--fs-ink); letter-spacing: -0.01em; }
[data-testid="stHeader"] { background: transparent; }

/* sidebar (dark navy, see .streamlit/config.toml) */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #141E44 0%, #1A2657 100%); }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
.fs-brand { display: flex; align-items: center; gap: 0.7rem; padding: 0.2rem 0 1rem 0;
  border-bottom: 1px solid rgba(255,255,255,0.12); margin-bottom: 0.6rem; }
.fs-logo { display: flex; align-items: flex-end; gap: 3px; height: 30px; padding: 5px 6px; border-radius: 7px;
  background: rgba(255,255,255,0.08); }
.fs-logo span { width: 5px; border-radius: 2px; }
.fs-brand-name { color: #FFFFFF; font-weight: 700; font-size: 1.3rem; letter-spacing: -0.01em; line-height: 1.1; }
.fs-brand-sub { color: #A9B4D6; font-size: 0.76rem; line-height: 1.35; margin-top: 0.15rem; }
.fs-side-label { color: #8E9AC4; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.1em;
  text-transform: uppercase; margin: 1.1rem 0 0.4rem 0; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.1rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label { width: 100%; padding: 0.42rem 0.7rem; border-radius: 7px; margin: 0; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p { color: #C9D1EC; font-size: 0.95rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: rgba(255,255,255,0.07); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: rgba(255,255,255,0.13); box-shadow: inset 3px 0 0 #F2B544; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color: #FFFFFF; font-weight: 650; }
.fs-side-model { display: flex; align-items: center; gap: 0.55rem; padding: 0.16rem 0; font-size: 0.87rem; color: #E3E8F6; }
.fs-side-model span.f { color: #8E9AC4; font-size: 0.75rem; margin-left: auto; }
.fs-side-model .fs-dot { box-shadow: 0 0 0 2px rgba(255,255,255,0.12); }
.fs-side-note { color: #A9B4D6; font-size: 0.77rem; line-height: 1.45; border-top: 1px solid rgba(255,255,255,0.12);
  padding-top: 0.8rem; }

/* headings */
.fs-eyebrow { font-size: 0.74rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 0.25rem; }
.fs-title { font-size: 2rem; font-weight: 750; color: var(--fs-ink); line-height: 1.15; }
.fs-subtitle { font-size: 1.02rem; color: var(--fs-muted); margin: 0.35rem 0 0 0; max-width: 56rem; line-height: 1.5; }
.fs-stripe { display: flex; gap: 3px; width: 8.5rem; height: 4px; margin: 0.8rem 0 1.3rem 0; }
.fs-stripe span { flex: 1; border-radius: 2px; }
.fs-section { margin: 1.8rem 0 0.7rem 0; padding-left: 0.75rem; border-left: 4px solid var(--fs-accent); }
.fs-section h3 { font-size: 1.22rem; font-weight: 700; margin: 0; padding: 0; color: var(--fs-ink); }
.fs-section p { color: var(--fs-muted); margin: 0.15rem 0 0 0; font-size: 0.93rem; }

/* overview hero */
.fs-hero { position: relative; border-radius: 14px; padding: 1.7rem 2rem 1.5rem 2rem; margin: 0.2rem 0 1.2rem 0;
  background: linear-gradient(120deg, #141E44 0%, #23337E 62%, #3346C2 100%); color: #FFFFFF; overflow: hidden; }
.fs-hero .fs-eyebrow { color: #F2B544; }
.fs-hero .fs-title { color: #FFFFFF; font-size: 2.4rem; }
.fs-hero .fs-subtitle { color: #D5DBF2; font-size: 1.05rem; max-width: 50rem; }
.fs-hero-models { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 1rem; }
.fs-hero-models > span { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.22rem 0.7rem; border-radius: 999px;
  background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.18); font-size: 0.85rem; color: #FFFFFF; }
.fs-hero-bars { position: absolute; right: 2rem; bottom: 0; display: flex; align-items: flex-end; gap: 8px; opacity: 0.9; }
.fs-hero-bars span { width: 16px; border-radius: 4px 4px 0 0; }

.fs-chips { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.4rem 0 0.8rem 0; }
.fs-chip { display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.3rem 0.85rem; border-radius: 999px;
  background: var(--t); color: var(--d); font-weight: 650; font-size: 1rem; border: 1px solid var(--t); }

/* statistic tiles */
.fs-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.8rem; margin: 0.3rem 0 1rem 0; }
.fs-stat { background: #FFFFFF; border: 1px solid var(--fs-line); border-top: 4px solid var(--c); border-radius: 10px;
  padding: 0.7rem 0.95rem 0.75rem 0.95rem; }
.fs-stat.accent { background: var(--t); border-color: var(--c); border-top-width: 4px; }
.fs-stat .v { color: var(--d); font-size: 1.55rem; font-weight: 750; line-height: 1.2; }
.fs-stat .l { color: var(--fs-muted); font-size: 0.8rem; margin-top: 0.1rem; }

/* boxes */
.fs-card { border: 1px solid var(--fs-line); border-top: 4px solid var(--c, var(--fs-accent)); border-radius: 10px;
  padding: 0.9rem 1.05rem; height: 100%; background: linear-gradient(180deg, var(--t, #F6F7FB) 0, #FFFFFF 3.2rem); }
.fs-card h4 { margin: 0 0 0.35rem 0; padding: 0; font-size: 1.02rem; font-weight: 700; color: var(--d, var(--fs-ink)); }
.fs-card p, .fs-card li { color: var(--fs-ink-2); font-size: 0.93rem; line-height: 1.5; margin: 0; }
.fs-card .muted { color: var(--fs-muted); }
.fs-note { border-left: 4px solid var(--fs-gold); background: #FDF6E6; color: #553E0E; padding: 0.6rem 0.9rem;
  border-radius: 0 8px 8px 0; font-size: 0.89rem; line-height: 1.5; margin: 0.4rem 0 0.9rem 0; }
.fs-info { border-left: 4px solid var(--fs-accent); background: var(--fs-accent-soft); color: #1F2A5C; padding: 0.6rem 0.9rem;
  border-radius: 0 8px 8px 0; font-size: 0.89rem; line-height: 1.5; margin: 0.4rem 0 0.9rem 0; }

/* model heading in result columns */
.fs-model-head { display: flex; align-items: center; gap: 0.55rem; padding: 0.55rem 0.75rem; border-radius: 9px;
  background: var(--t); border-top: 4px solid var(--c); margin-bottom: 0.5rem; }
.fs-dot { width: 0.72rem; height: 0.72rem; border-radius: 50%; flex: none; display: inline-block; }
.fs-model-name { font-weight: 750; font-size: 1.04rem; color: var(--d, var(--fs-ink)); }
.fs-model-note { display: block; font-size: 0.78rem; color: var(--fs-muted); line-height: 1.3; }
.fs-model-stat { margin-left: auto; text-align: right; font-size: 0.8rem; color: var(--fs-muted); white-space: nowrap; }
.fs-model-stat b { color: var(--fs-ink); }

/* ranked passage */
.fs-hit { border-bottom: 1px solid var(--fs-line-soft); padding: 0.75rem 0.5rem 0.65rem 0.5rem; margin: 0; border-radius: 6px; }
.fs-hit.relevant { border-left: 4px solid var(--fs-good); padding-left: 0.6rem; background: var(--fs-good-bg); border-radius: 0 8px 8px 0; }
.fs-hit-head { display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; margin-bottom: 0.4rem; }
.fs-rank { display: inline-flex; align-items: center; justify-content: center; min-width: 1.7rem; height: 1.7rem;
  padding: 0 0.3rem; border-radius: 999px; font-weight: 750; font-size: 0.85rem; color: var(--d, var(--fs-ink));
  background: var(--t, var(--fs-line-soft)); }
.fs-rank:empty { display: none; }
.fs-docid { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.8rem; color: var(--fs-muted); }
.fs-badge { font-size: 0.76rem; color: var(--fs-muted); }
.fs-badge.good { color: #FFFFFF; background: var(--fs-good); font-weight: 650; padding: 0.08rem 0.55rem; border-radius: 999px; }
.fs-scorewrap { margin-left: auto; display: flex; align-items: center; gap: 0.5rem; }
.fs-scorebar { width: 4.5rem; height: 0.4rem; background: var(--fs-line-soft); overflow: hidden; border-radius: 999px; }
.fs-scorebar > div { height: 100%; border-radius: 999px; }
.fs-score { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.8rem; color: var(--fs-ink); }
.fs-passage { font-size: 0.93rem; line-height: 1.58; color: var(--fs-ink-2); overflow-wrap: anywhere; }
.fs-more summary { cursor: pointer; color: var(--fs-accent); font-weight: 600; font-size: 0.8rem; margin-top: 0.3rem; list-style: none; }
.fs-more summary::-webkit-details-marker { display: none; }
.fs-more[open] summary .closed, .fs-more:not([open]) summary .open { display: none; }
.fs-hit:has(.fs-more[open]) .fs-snippet { display: none; }
.fs-passage mark { background: var(--fs-mark); color: var(--fs-ink); padding: 0 0.12rem; border-radius: 3px; }
.fs-breakdown { display: flex; flex-wrap: wrap; gap: 0.35rem 1rem; margin-top: 0.4rem; font-size: 0.8rem; color: var(--fs-muted); }
.fs-breakdown b { color: var(--fs-ink); }
.fs-results-for { margin: 0.3rem 0 0.6rem 0; color: var(--fs-muted); font-size: 0.9rem; }
.fs-results-for b { color: var(--fs-ink); }

/* query banner */
.fs-query { border-left: 4px solid var(--fs-accent); background: var(--fs-accent-soft); border-radius: 0 10px 10px 0;
  padding: 0.65rem 1rem; margin: 0.3rem 0 1rem 0; }
.fs-query .q { font-size: 1.15rem; font-weight: 700; color: var(--fs-ink); line-height: 1.4; }
.fs-query .m { color: var(--fs-muted); font-size: 0.84rem; margin-top: 0.15rem; }

/* contribution bar (weighted fusion and RRF breakdowns) */
.fs-stack { display: flex; height: 0.95rem; width: 100%; background: var(--fs-line-soft); margin: 0.25rem 0 0.2rem 0;
  border-radius: 999px; overflow: hidden; }
.fs-stack > div { height: 100%; }
.fs-legend { font-size: 0.8rem; color: var(--fs-muted); }

/* presentation */
.fs-slide-kicker { display: inline-block; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
  padding: 0.22rem 0.7rem; border-radius: 999px; color: var(--d, var(--fs-accent)); background: var(--t, var(--fs-accent-soft)); }
.fs-slide-title { font-size: 2.15rem; font-weight: 750; color: var(--fs-ink); line-height: 1.18; margin: 0.55rem 0 0 0; }
.fs-slide-rule { width: 3.5rem; height: 5px; border-radius: 3px; background: var(--c, var(--fs-accent)); margin: 0.6rem 0 0.2rem 0; }
.fs-slide-lead { font-size: 1.2rem; color: var(--fs-ink-2); line-height: 1.5; max-width: 60rem; margin: 0.5rem 0 1rem 0; }
.fs-big { font-size: 1.12rem; line-height: 1.6; color: var(--fs-ink-2); }
.fs-big li { margin-bottom: 0.35rem; }
.fs-big li::marker { color: var(--fs-accent); }
.fs-progress { display: flex; gap: 4px; margin: 0.35rem 0 1rem 0; }
.fs-progress > div { flex: 1; height: 6px; border-radius: 3px; }
.fs-ranklist { border: 1px solid var(--fs-line); border-radius: 10px; padding: 0.55rem 0.8rem; background: #FFFFFF; }
.fs-ranklist .row { display: flex; gap: 0.6rem; padding: 0.25rem 0; font-size: 0.98rem; border-bottom: 1px solid var(--fs-line-soft); }
.fs-ranklist .row:last-child { border-bottom: none; }
.fs-ranklist .r { width: 1.6rem; color: var(--fs-muted); }
.fs-ranklist .rel { color: var(--fs-good); font-weight: 700; }
.fs-ranklist .s { margin-left: auto; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.88rem; color: var(--fs-muted); }
.fs-token { display: inline-block; padding: 0.12rem 0.45rem; margin: 0.12rem; border: 1px solid #C9D0F2;
  border-radius: 6px; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.9rem; background: var(--fs-accent-soft); color: #1F2A5C; }
.fs-token.drop { color: var(--fs-faint); text-decoration: line-through; background: var(--fs-surface); border-color: var(--fs-line); }
.fs-token.changed { border-color: #E6B95A; background: #FDF3DC; color: #553E0E; }

/* streamlit widgets */
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] { gap: 0; flex-wrap: wrap; row-gap: 0.3rem; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label {
  margin: 0 -1px 0 0; padding: 0.32rem 0.85rem; border: 1px solid var(--fs-line); background: #FFFFFF; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:first-child { border-radius: 8px 0 0 8px; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:last-child { border-radius: 0 8px 8px 0; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child { display: none; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label p { color: var(--fs-ink-2); font-size: 0.9rem; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
  background: var(--fs-accent); border-color: var(--fs-accent); z-index: 1; }
[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p { color: #FFFFFF; font-weight: 650; }
.stTabs [data-baseweb="tab-list"] { gap: 0.3rem; border-bottom: 1px solid var(--fs-line); }
.stTabs [data-baseweb="tab"] { padding: 0 0.4rem; }
.stTabs [data-baseweb="tab"] p { font-size: 0.95rem; font-weight: 600; }
.stTabs [aria-selected="true"] p { color: var(--fs-accent); }
[data-testid="stMain"] [data-testid="stExpander"] details { border-radius: 10px; }
[data-testid="stMain"] [data-testid="stExpander"] summary p { color: var(--fs-ink-2); font-size: 0.88rem; font-weight: 600; }
[data-testid="stMain"] [data-testid="stBaseButton-secondary"] { border-radius: 8px; }
[data-testid="stMain"] [data-testid="stBaseButton-primary"] { border-radius: 8px; }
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
PAGE_EYEBROWS = {"Search": ("Live retrieval", PRIMARY), "Compare models": ("Live retrieval", PRIMARY),
                 "Query explorer": ("Benchmark replay", TEAL), "Evaluation": ("Results", TEAL),
                 "Methods": ("How it works", PLUM), "Dataset": ("Data", GOLD)}


def colour_vars(colour, alpha=0.1):
    """CSS custom properties for one accent: --c colour, --t soft tint, --d darker shade for text."""
    return f"--c:{colour};--t:{tint(colour, alpha)};--d:{shade(colour, 0.28)}"


def sidebar_brand():
    bars = "".join(f'<span style="height:{h}px;background:{MODEL_COLORS[label(m)]}"></span>'
                   for m, h in zip(MODEL_ORDER, (9, 13, 17, 19, 21)))
    st.sidebar.markdown(f'<div class="fs-brand"><div class="fs-logo">{bars}</div><div>'
                        '<div class="fs-brand-name">FinSearch</div>'
                        '<div class="fs-brand-sub">Financial passage retrieval<br>FiQA-2018 · DS5603 IR</div></div></div>',
                        unsafe_allow_html=True)


def sidebar_label(text):
    st.sidebar.markdown(f'<div class="fs-side-label">{esc(text)}</div>', unsafe_allow_html=True)


def sidebar_models():
    rows = "".join(f'<div class="fs-side-model">{dot(n)}<span>{label(n)}</span><span class="f">{MODEL_FAMILY[n]}</span></div>'
                   for n in MODEL_ORDER)
    st.sidebar.markdown(rows, unsafe_allow_html=True)


def page_header(title, subtitle="", eyebrow=None, colour=None):
    default = PAGE_EYEBROWS.get(title, (None, PRIMARY))
    eyebrow, colour = eyebrow or default[0], colour or default[1]
    html_block((f'<div class="fs-eyebrow" style="color:{shade(colour, 0.1)}">{esc(eyebrow)}</div>' if eyebrow else "")
               + f'<div class="fs-title">{esc(title)}</div>'
               + (f'<div class="fs-subtitle">{subtitle}</div>' if subtitle else "")
               + f'<div class="fs-stripe">{_stripe()}</div>')


def hero(eyebrow, title, subtitle):
    """Overview banner: the project name on navy, with the five models as labelled chips."""
    chips = "".join(f'<span>{dot(m)}{label(m)}</span>' for m in MODEL_ORDER)
    bars = "".join(f'<span style="height:{h}px;background:{MODEL_COLORS[label(m)]}"></span>'
                   for m, h in zip(MODEL_ORDER, (30, 44, 62, 66, 72)))
    html_block(f'<div class="fs-hero"><div class="fs-eyebrow">{esc(eyebrow)}</div><div class="fs-title">{esc(title)}</div>'
               f'<div class="fs-subtitle">{subtitle}</div><div class="fs-hero-models">{chips}</div>'
               f'<div class="fs-hero-bars">{bars}</div></div>')


def model_chips(names=MODEL_ORDER):
    """The models as soft chips in their own colours (light backgrounds)."""
    chips = "".join(f'<span class="fs-chip" style="{colour_vars(color(n), 0.12)}">{dot(n)}{label(n)}</span>' for n in names)
    html_block(f'<div class="fs-chips">{chips}</div>')


def section(title, text="", colour=None):
    style = f' style="border-left-color:{colour}"' if colour else ""
    html_block(f'<div class="fs-section"{style}><h3>{esc(title)}</h3>' + (f"<p>{text}</p>" if text else "") + "</div>")


def kpis(items):
    """items: (label, value, sub, accent?[, colour]). Compact coloured tiles, one brand colour each."""
    cells = []
    for i, item in enumerate(items):
        l, v, s, accent = item[:4]
        colour = item[4] if len(item) > 4 else BRAND_SEQUENCE[i % len(BRAND_SEQUENCE)]
        cells.append(f'<div class="fs-stat{" accent" if accent else ""}" style="{colour_vars(colour, 0.08)}">'
                     f'<div class="v">{esc(v)}</div><div class="l">{esc(l)}' + (f" · {s}" if s else "") + "</div></div>")
    html_block(f'<div class="fs-stats">{"".join(cells)}</div>')


def card(title, body, extra_class="", colour=None):
    style = f' style="{colour_vars(colour, 0.09)}"' if colour else ""
    html_block(f'<div class="fs-card {extra_class}"{style}><h4>{esc(title)}</h4><p>{body}</p></div>')


def note(text, kind="note"):
    html_block(f'<div class="fs-{kind}">{text}</div>')


def disclaimer():
    st.caption("FiQA passages are historical community answers. They are shown to demonstrate retrieval, "
               "not as financial advice.")


def model_heading(name, stat=""):
    html_block(f'<div class="fs-model-head" style="{colour_vars(color(name), 0.1)}">{dot(name)}<div><span class="fs-model-name">{label(name)}</span> '
               f'<span class="fs-model-note">{esc(MODEL_BLURBS.get(name, ""))}</span></div>'
               + (f'<div class="fs-model-stat">{stat}</div>' if stat else "") + "</div>")


def query_banner(text, meta, colour=None):
    style = f' style="border-left-color:{colour};background:{tint(colour, 0.09)}"' if colour else ""
    html_block(f'<div class="fs-query"{style}><div class="q">{esc(text)}</div><div class="m">{meta}</div></div>')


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
        f'<div class="fs-hit{" relevant" if relevant else ""}" style="{colour_vars(bar_color, 0.14)}">'
        f'<div class="fs-hit-head"><span class="fs-rank">{rank}</span><span class="fs-docid">Passage {esc(document_id)}</span>{badge_html}'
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
