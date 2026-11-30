"""How each model and metric works — the formulas actually implemented, with settings from config.py."""
import streamlit as st
from config import DEFAULTS
from src.ui import theme

MODELS = (
    ("tfidf", "TF-IDF + cosine similarity",
     r"w_{t,d} = \mathrm{tf}_{t,d}\cdot\Big(\ln\frac{1+N}{1+\mathrm{df}_t}+1\Big),\qquad "
     r"\mathrm{score}(q,d)=\frac{\vec q\cdot\vec d}{\lVert\vec q\rVert\,\lVert\vec d\rVert}",
     "Each passage becomes a sparse vector over the 80k-word vocabulary; rare words weigh more. The question is "
     "vectorised the same way and passages are ranked by cosine similarity.",
     "The fastest model here, fully transparent, no training.", "Raw term frequency is unbounded; no length normalisation "
     "beyond the vector norm; misses synonyms and paraphrases.",
     "scikit-learn TfidfVectorizer · smoothed IDF · L2 norm · lowercase word tokens"),
    ("bm25", "Okapi BM25",
     r"\mathrm{score}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\cdot\frac{\mathrm{tf}_{t,d}\,(k_1+1)}"
     r"{\mathrm{tf}_{t,d}+k_1\big(1-b+b\,\frac{|d|}{\mathrm{avgdl}}\big)}",
     "The probabilistic relevance framework. Repeating a word helps with diminishing returns (k₁ saturation), and "
     "long passages are penalised for having more chances to match (b length normalisation).",
     "Strong classic baseline; principled term weighting.", "Still purely lexical — a question about "
     "“clearing a home loan” cannot match a passage that only says “prepay the mortgage”.",
     f"rank_bm25 BM25Okapi · k₁ = {DEFAULTS.bm25_k1} · b = {DEFAULTS.bm25_b} · ε = {DEFAULTS.bm25_epsilon}"),
    ("dense", "Dense retrieval (bi-encoder)",
     r"\vec q = f_\theta(q),\;\; \vec d = f_\theta(d),\qquad \mathrm{score}(q,d)=\cos(\vec q,\vec d)"
     r"=\frac{\vec q\cdot\vec d}{\lVert\vec q\rVert\,\lVert\vec d\rVert}",
     "A pretrained transformer (MiniLM-L6) maps questions and passages into the same 384-dimensional space, where "
     "closeness reflects meaning. Passage vectors are computed once and cached; search is an exact dot product "
     "against all 57,638 vectors.",
     "Bridges the vocabulary gap; best single model here.", "Needs a neural model and a one-off 41-minute CPU "
     "encoding; passages beyond 256 word-pieces are truncated; less precise on exact names and numbers.",
     f"{DEFAULTS.dense_model.split('/')[-1]} · pinned revision · L2-normalised float32 · exact (no ANN index)"),
    ("hybrid_rrf", "Hybrid — reciprocal rank fusion",
     r"\mathrm{RRF}(d)=\sum_{r\in\{\mathrm{BM25},\,\mathrm{Dense}\}}\frac{1}{k+\mathrm{rank}_r(d)}",
     "Each component proposes its top-100 passages; a passage earns 1/(k + rank) from every list it appears in. "
     "Only ranks are used, so the incompatible score scales never meet.",
     "Simple, scale-free, no score calibration needed.", "Gives both lists an equal vote — costly when one "
     "component is much weaker, as BM25 is on FiQA.",
     f"top-{DEFAULTS.fusion_candidate_k} candidates per component · k = {DEFAULTS.rrf_k} (chosen on dev)"),
    ("hybrid_weighted", "Hybrid — weighted score fusion",
     r"\hat s_r(d)=\frac{s_r(d)-\min s_r}{\max s_r-\min s_r},\qquad "
     r"\mathrm{score}(d)=\alpha\,\hat s_{\mathrm{BM25}}(d)+(1-\alpha)\,\hat s_{\mathrm{Dense}}(d)",
     "Scores in each candidate list are min-max normalised to [0, 1] per question, then mixed. A passage missing "
     "from one list gets 0 from it. α is the lexical share, chosen on the dev split.",
     "Lets a weaker but complementary signal contribute in proportion — the best model here.",
     "Needs tuning data for α; min-max is sensitive to outlier scores.",
     f"top-{DEFAULTS.fusion_candidate_k} candidates per component · α = {DEFAULTS.hybrid_alpha} "
     f"(BM25) / {1 - DEFAULTS.hybrid_alpha:.2f} (Dense), chosen on dev"),
)

METRICS = (
    ("Precision@k", r"P@k=\frac{|\mathrm{Rel}\cap\mathrm{Top}_k|}{k}", "Share of the top-k that is relevant."),
    ("Recall@k", r"R@k=\frac{|\mathrm{Rel}\cap\mathrm{Top}_k|}{|\mathrm{Rel}|}", "Share of all relevant passages found."),
    ("F1@k", r"F_1@k=\frac{2\,P@k\cdot R@k}{P@k+R@k}", "Harmonic mean of precision and recall."),
    ("MRR@k", r"\mathrm{RR}@k=\frac{1}{\mathrm{rank\ of\ first\ relevant}}\ (0\text{ if none in top-}k)",
     "How early the first correct answer appears — what a user scanning results feels."),
    ("MAP@k", r"\mathrm{AP}@k=\frac{1}{|\mathrm{Rel}|}\sum_{i\le k} P@i\cdot\mathrm{rel}_i",
     "Precision averaged at each relevant hit; divided by all relevant passages (trec_eval map_cut)."),
    ("nDCG@k", r"\mathrm{nDCG}@k=\frac{\sum_{i\le k}\mathrm{rel}_i/\log_2(i+1)}{\mathrm{IDCG}@k}",
     "Rewards relevant passages near the top with a log discount; 1 = ideal order. Primary metric."),
)


def render(data_dir, output_dir):
    theme.page_header(
        "How it works", "Methods",
        "The exact formulas and settings used in this project — three baselines spanning the IR spectrum from "
        "vector-space to neural retrieval, and two ways of fusing lexical and semantic evidence.")
    tabs = st.tabs([":material/model_training: Retrieval models", ":material/rule: Evaluation metrics",
                    ":material/verified: Experimental protocol"])
    with tabs[0]:
        for name, title, formula, what, pro, con, settings in MODELS:
            with st.container(border=True):
                head, body = st.columns([1, 2.2], gap="large")
                with head:
                    theme.model_heading(name)
                    theme.html_block(f'<div class="fs-formula-label">Settings used</div>'
                                     f'<div class="fs-model-note" style="font-size:.84rem">{theme.esc(settings)}</div>')
                with body:
                    st.markdown(f"#### {title}")
                    st.latex(formula)
                    st.markdown(what)
                    theme.html_block(f'<div class="fs-pros"><div><b style="color:#137A3E">Strength</b>{theme.esc(pro)}'
                                     f'</div><div><b style="color:#9A3412">Limitation</b>{theme.esc(con)}</div></div>')
    with tabs[1]:
        theme.note("Binary relevance from FiQA's judgments. Every metric is computed per question and then "
                   "macro-averaged, so each question counts equally. Precision, Recall, MAP and nDCG come from "
                   "<code>pytrec_eval</code> (the trec_eval reference implementation); F1 and MRR are computed "
                   "from the same ranked lists.", "info")
        for row in (METRICS[:3], METRICS[3:]):
            for column, (name, formula, text) in zip(st.columns(3, gap="medium"), row):
                with column, st.container(border=True):
                    st.markdown(f"**{name}**")
                    st.latex(formula)
                    st.caption(text)
    with tabs[2]:
        left, right = st.columns(2, gap="large")
        with left:
            theme.card("Train / dev / test discipline",
                       "No model is trained on FiQA. The only tuned settings — the fusion weight α and the RRF "
                       "constant k — were selected on the <b>dev</b> split (500 questions) and frozen before the "
                       "<b>test</b> split (648 questions) was evaluated. Every reported number is test.", icon="🧪")
            st.write("")
            theme.card("No label leakage",
                       "Retrievers are constructed from the corpus text alone. Relevance judgments are loaded only "
                       "by the evaluator and by the Query explorer's answer key — never by a model.", icon="🔒")
        with right:
            theme.card("Significance testing",
                       "Differences are tested with a two-sided paired randomization (sign-flip) test on "
                       "per-question scores, 10,000 permutations — the standard test for IR comparisons. With 10 "
                       "model pairs, a Bonferroni threshold of p < 0.005 is also reported.", icon="⚖️")
            st.write("")
            theme.card("Fair cost measurement",
                       "Models run one after another on the same CPU. Initialization (index building or cache "
                       "loading) is timed separately from per-question latency, which includes query encoding "
                       "for Dense and both component searches plus fusion for the hybrids.", icon="⏱️")
