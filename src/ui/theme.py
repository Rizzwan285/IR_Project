"""Presentation chrome for the FinSearch interface.

Styling only. Colours match .streamlit/config.toml and src/evaluation/visualizations.py
so the interface, the saved figures and the slides read as one system.
"""
import streamlit as st

MODEL_COLORS = {"TF-IDF": "#2878A6", "BM25": "#D97732", "Dense": "#299B83"}
MODEL_BLURBS = {
    "tfidf": "Sparse lexical · cosine over TF-IDF weights",
    "bm25": "Sparse lexical · Okapi BM25 saturation and length normalisation",
    "dense": "Semantic · exact cosine over pretrained MiniLM embeddings",
}

CSS = """
<style>
:root {
  --fs-ink: #183343;
  --fs-muted: #5a7183;
  --fs-line: #dce6ec;
  --fs-surface: #f7fafb;
  --fs-accent: #147d75;
}
.block-container { max-width: 1240px; padding-top: 3.6rem; padding-bottom: 3rem; }
h1 { letter-spacing: -0.035em; font-weight: 700; margin-bottom: 0.1rem; }
h2, h3 { letter-spacing: -0.02em; }

.fs-eyebrow {
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.16em;
  text-transform: uppercase; color: var(--fs-accent); margin-bottom: 0.35rem;
}
.fs-lede { font-size: 1.03rem; color: var(--fs-muted); margin-bottom: 0.5rem; }
.fs-disclaimer {
  border-left: 3px solid #d9a23a; background: #fdf8ec; color: #6b5423;
  padding: 0.6rem 0.9rem; border-radius: 0 6px 6px 0; font-size: 0.84rem;
  margin: 0.8rem 0 1.4rem 0;
}

/* Ranked result card */
.fs-hit { border: 1px solid var(--fs-line); border-radius: 10px; padding: 0.9rem 1.1rem;
          margin-bottom: 0.75rem; background: #fff; }
.fs-hit-head { display: flex; align-items: baseline; gap: 0.65rem; margin-bottom: 0.45rem; flex-wrap: wrap; }
.fs-rank {
  display: inline-flex; align-items: center; justify-content: center;
  min-width: 1.6rem; height: 1.6rem; border-radius: 50%;
  background: var(--fs-accent); color: #fff; font-size: 0.8rem; font-weight: 700;
}
.fs-docid { font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 0.82rem; color: var(--fs-muted); }
.fs-score {
  margin-left: auto; font-family: ui-monospace, Menlo, monospace; font-size: 0.78rem;
  background: var(--fs-surface); border: 1px solid var(--fs-line);
  padding: 0.12rem 0.5rem; border-radius: 999px; color: var(--fs-ink);
}
.fs-passage { font-size: 0.93rem; line-height: 1.55; color: var(--fs-ink); white-space: pre-wrap; }

/* Model column header in comparison mode */
.fs-model-head { border-top: 3px solid var(--fs-line); padding-top: 0.6rem; margin-bottom: 0.7rem; }
.fs-model-name { font-weight: 700; font-size: 1.05rem; color: var(--fs-ink); }
.fs-model-note { font-size: 0.78rem; color: var(--fs-muted); }

[data-testid="stMetric"] {
  background: var(--fs-surface); border: 1px solid var(--fs-line);
  border-radius: 10px; padding: 0.85rem 1rem;
}
[data-testid="stMetricLabel"] { color: var(--fs-muted); }

@media (prefers-color-scheme: dark) {
  .fs-hit { background: rgba(255,255,255,0.03); border-color: rgba(255,255,255,0.14); }
  .fs-passage, .fs-model-name { color: #e8eef2; }
  .fs-disclaimer { background: rgba(217,162,58,0.12); color: #e7cf9b; }
}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def header():
    st.markdown('<div class="fs-eyebrow">DS5603 · Information Retrieval · Phase 1 baselines</div>',
                unsafe_allow_html=True)
    st.title("FinSearch")
    st.markdown('<div class="fs-lede">Ask a financial question and retrieve answer passages from the '
                'BEIR FiQA-2018 collection with three independent retrieval models.</div>',
                unsafe_allow_html=True)


def disclaimer():
    st.markdown('<div class="fs-disclaimer"><strong>Not financial advice.</strong> FiQA contains historical '
                'community finance Q&amp;A text. Passages are unverified, may be outdated, and are shown only '
                'to demonstrate retrieval behaviour.</div>', unsafe_allow_html=True)


def model_heading(name, label):
    st.markdown(f'<div class="fs-model-head"><div class="fs-model-name">{label}</div>'
                f'<div class="fs-model-note">{MODEL_BLURBS.get(name, "")}</div></div>',
                unsafe_allow_html=True)


def score_help():
    st.caption("Retrieval scores rank passages **within one model only**. They are not probabilities, "
               "not comparable across models, and not accuracy measurements — an interactive query has no "
               "relevance judgments, so no accuracy can be computed for it.")


def grouped_bars(frame, x_title, y_title, *, colors=None, y_domain=None, fmt=".4f"):
    """A *grouped* (never stacked) bar chart from a wide frame: index = x, columns = series.

    Streamlit's st.bar_chart stacks wide frames and sorts categories alphabetically, which
    would imply that metric families add up and would scramble their conventional order.
    Altair ships with Streamlit, so grouping and explicit ordering cost no new dependency.
    """
    import altair as alt

    name = frame.index.name or "Category"
    categories, series = list(frame.index), list(frame.columns)
    long = frame.rename_axis(name).reset_index().melt(id_vars=name, var_name="Series", value_name="Value")
    scale = alt.Scale(domain=series, range=[colors[s] for s in series]) if colors else alt.Undefined
    return alt.Chart(long).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X(f"{name}:N", title=x_title, sort=categories, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Series:N", sort=series),
        y=alt.Y("Value:Q", title=y_title,
                scale=alt.Scale(domain=y_domain) if y_domain else alt.Undefined),
        color=alt.Color("Series:N", title=None, sort=series, scale=scale,
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip(f"{name}:N"), alt.Tooltip("Series:N"), alt.Tooltip("Value:Q", format=fmt)],
    ).properties(height=340)
