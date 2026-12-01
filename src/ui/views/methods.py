"""The five retrieval methods and six metrics, with the formulas and settings actually used."""
import pandas as pd
import streamlit as st
from config import DEFAULTS
from src.ui import provenance, theme

MODELS = (
    ("tfidf", "TF-IDF",
     "Represents the question and each passage as a vector of word weights and ranks passages by cosine similarity.",
     "A word gets more weight when it appears often in the passage (tf) and rarely in the collection (IDF).",
     "Sharing several rare, specific words with the question.",
     "Only exact (stemmed) word matches count, so synonyms and paraphrases are missed.",
     r"w_{t,d}=\mathrm{tf}_{t,d}\cdot\Big(\ln\frac{1+N}{1+\mathrm{df}_t}+1\Big),\qquad "
     r"\mathrm{score}(q,d)=\frac{\vec q\cdot\vec d}{\lVert\vec q\rVert\,\lVert\vec d\rVert}",
     "scikit-learn TfidfVectorizer: raw tf, smoothed IDF, L2-normalized vectors"),
    ("bm25", "BM25",
     "A probabilistic keyword model. It rewards important words while limiting the effect of repetition and "
     "accounting for passage length.",
     "Each matching query word adds IDF x a saturating tf term. k1 controls saturation, b controls length "
     "normalization.",
     "Containing rare query words a few times, in a passage that is not unusually long.",
     "Still keyword matching: \"clear my home loan\" cannot match a passage that only says \"prepay the mortgage\".",
     r"\mathrm{score}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\cdot\frac{\mathrm{tf}_{t,d}\,(k_1+1)}"
     r"{\mathrm{tf}_{t,d}+k_1\big(1-b+b\,\frac{|d|}{\mathrm{avgdl}}\big)},\qquad "
     r"\mathrm{IDF}(t)=\ln\frac{N-\mathrm{df}_t+0.5}{\mathrm{df}_t+0.5}",
     f"k1 = {DEFAULTS.bm25_k1}, b = {DEFAULTS.bm25_b} (dev grid), epsilon = {DEFAULTS.bm25_epsilon}; formula of "
     "rank_bm25 BM25Okapi, computed with an inverted index"),
    ("dense", "Dense retrieval (MiniLM)",
     "A pretrained sentence encoder turns the question and each passage into a 384-number embedding; passages "
     "are ranked by cosine similarity.",
     "Texts with similar meaning get nearby embeddings, even when they use different words.",
     "Expressing the same idea as the question, in any wording.",
     "Less precise on exact names, numbers and rare terms; passages longer than 256 word pieces are truncated; "
     "the model is not trained on our data.",
     r"\vec q=f(q),\;\vec d=f(d),\qquad \mathrm{score}(q,d)=\cos(\vec q,\vec d)",
     f"{DEFAULTS.dense_model.split('/')[-1]}, pinned revision, embeddings computed once and cached, exact search"),
    ("hybrid_rrf", "Hybrid RRF",
     "Takes the BM25 and Dense ranked lists and adds 1 / (k + rank) from each list.",
     "Only positions matter, so the different score scales never meet.",
     "Being near the top of both lists.",
     "Gives both lists an equal say, even though BM25 is much weaker than Dense on FiQA.",
     r"\mathrm{RRF}(d)=\frac{1}{k+\mathrm{rank}_{\mathrm{BM25}}(d)}+\frac{1}{k+\mathrm{rank}_{\mathrm{Dense}}(d)}",
     f"k = {DEFAULTS.rrf_k}, top {DEFAULTS.fusion_candidate_k} candidates from each model (dev-tuned)"),
    ("hybrid_weighted", "Hybrid Weighted",
     "Rescales each model's scores to 0..1 for this question (min-max), then mixes them with weight alpha.",
     "alpha x normalized BM25 + (1 - alpha) x normalized Dense.",
     "A strong Dense score plus some keyword evidence from BM25.",
     "alpha must be tuned, and min-max scaling depends on the best and worst candidates in each list.",
     r"\hat s(d)=\frac{s(d)-\min s}{\max s-\min s},\qquad \mathrm{score}(d)=\alpha\,\hat s_{\mathrm{BM25}}(d)+"
     r"(1-\alpha)\,\hat s_{\mathrm{Dense}}(d)",
     f"alpha = {DEFAULTS.hybrid_alpha}, top {DEFAULTS.fusion_candidate_k} candidates from each model (dev-tuned)"),
)

METRICS = (
    ("Precision@k", r"P@k=\frac{\#\text{relevant in top }k}{k}", "Share of the top k that is relevant."),
    ("Recall@k", r"R@k=\frac{\#\text{relevant in top }k}{\#\text{relevant}}", "Share of all relevant passages found."),
    ("F1@k", r"F_1=\frac{2PR}{P+R}", "Balance of precision and recall."),
    ("MRR@k", r"\mathrm{RR}=\frac{1}{\text{rank of first relevant}}", "How early the first relevant passage appears."),
    ("MAP@k", r"\mathrm{AP}@k=\frac{1}{\#\text{relevant}}\sum_{i\le k}P@i\cdot\mathrm{rel}_i",
     "Precision averaged at every relevant position."),
    ("nDCG@k", r"\mathrm{nDCG}@k=\frac{\sum_{i\le k}\mathrm{rel}_i/\log_2(i+1)}{\mathrm{ideal}}",
     "Rewards relevant passages near the top. Primary metric."),
)


def render(data_dir, output_dir):
    theme.page_header("Methods", "How each model decides relevance, and where every setting comes from.")
    tabs = st.tabs(["Retrieval models", "Evaluation metrics", "Parameters"])
    with tabs[0]:
        for name, title, what, how, high, limit, formula, settings in MODELS:
            theme.html_block(f'<div class="fs-section" style="border-left-color:{theme.color(name)}"><h3>{theme.dot(name)} '
                             f'{theme.esc(title)}</h3></div>')
            left, right = st.columns([1.1, 1], gap="large")
            with left:
                st.markdown(f"**What it does.** {what}\n\n**How it decides relevance.** {how}")
            with right:
                st.markdown(f"**High score.** {high}\n\n**Main limitation.** {limit}")
            with st.expander("Formula and settings"):
                st.latex(formula)
                st.caption(settings)
        st.caption("TF-IDF and BM25 index terms after stopword removal and Porter stemming (chosen on dev). "
                   "Dense reads the raw text, because the encoder was trained on natural sentences.")
    with tabs[1]:
        st.markdown("Every metric is computed per question with binary relevance and then averaged, so each "
                    "question counts equally. Precision, Recall, MAP and nDCG come from pytrec_eval.")
        for row in (METRICS[:3], METRICS[3:]):
            for column, (name, formula, text) in zip(st.columns(3, gap="medium"), row):
                with column:
                    st.markdown(f"**{name}**")
                    st.latex(formula)
                    st.caption(text)
    with tabs[2]:
        st.markdown("Library defaults, properties of the pretrained model, engineering choices, and values "
                    "tuned on the dev split are kept apart.")
        st.dataframe(pd.DataFrame(provenance.rows()).astype(str), hide_index=True, width="stretch")
        st.caption("Dev (500 questions) chooses settings; test (648 questions) is only used to report the frozen "
                   "configuration. Nothing is trained, so the 5,500 training questions are not needed.")
