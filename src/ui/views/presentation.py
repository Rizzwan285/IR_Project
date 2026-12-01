"""Presentation: the whole project in 16 sections, one idea per section, from saved artifacts only.

Opening this page never retrieves or evaluates anything. Experimental numbers come from
outputs/ and outputs/presentation/; small teaching examples are computed from constructed data
and are labelled "illustrative". The section number survives a visit to the demo pages.
"""
import json
import math
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st
from config import DEFAULTS, ORIGINAL_SETTINGS, OUTPUT_DIR
from src.preprocessing import TextPreprocessor
from src.ui import charts, diagrams, provenance, resources, theme
from src.ui import report_service as reports

STATE = "presentation_section"


# ----------------------------------------------------------------------------- data and small helpers
@st.cache_data(show_spinner=False)
def _json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class Context:
    def __init__(self, data_dir, output_dir):
        self.data_dir, self.output_dir = data_dir, str(output_dir)

    def artifact(self, name):
        return resources.artifact(self.output_dir, name)

    def report(self):
        try:
            return resources.report(self.output_dir)
        except Exception:
            return None

    def summary(self):
        return _json(str(OUTPUT_DIR / "dataset_summary.json"))


GROUP_COLOURS = {"background": theme.PRIMARY, "demo": theme.GOLD, "evaluation": theme.TEAL, "wrap-up": theme.PLUM}
SECTION_MODEL = {5: "tfidf", 6: "bm25", 7: "dense", 8: "hybrid_rrf", 9: "hybrid_weighted"}


def section_colour(number):
    """Model sections use their model's colour; the others use the colour of their group."""
    if number in SECTION_MODEL:
        return theme.color(SECTION_MODEL[number])
    group = "background" if number <= 4 else "demo" if number == 10 else "evaluation" if number <= 14 else "wrap-up"
    return GROUP_COLOURS[group]


def slide(number, title, lead=None):
    name = SECTIONS[number - 1][0]
    vars_ = theme.colour_vars(section_colour(number), 0.12)
    theme.html_block(f'<div style="{vars_}"><div class="fs-slide-kicker">Section {number} · {theme.esc(name)}</div>'
                     f'<div class="fs-slide-title">{theme.esc(title)}</div><div class="fs-slide-rule"></div>'
                     + (f'<div class="fs-slide-lead">{lead}</div>' if lead else "") + "</div>")


def progress(index):
    """One segment per section in its colour: solid up to the current section, faint after it."""
    cells = "".join(f'<div style="background:{section_colour(i + 1) if i <= index else theme.tint(section_colour(i + 1), 0.18)}"'
                    f' title="{i + 1}. {theme.esc(SECTIONS[i][0])}"></div>' for i in range(len(SECTIONS)))
    theme.html_block(f'<div class="fs-progress">{cells}</div>')


def bullets(items):
    theme.html_block('<ul class="fs-big">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>")


def missing(what, command):
    theme.note(f"{what} is not available yet. Run <code>{command}</code>.", "info")


def illustrative():
    st.caption("Illustrative example with constructed data.")


def ranklist(rows, title=None):
    """rows: (rank, label, relevant?, score text)."""
    head = f'<div style="font-weight:650;margin-bottom:0.3rem">{theme.esc(title)}</div>' if title else ""
    body = "".join(f'<div class="row"><span class="r">{r}</span><span class="{"rel" if rel else ""}">{theme.esc(text)}'
                   f'{" (relevant)" if rel else ""}</span><span class="s">{theme.esc(s)}</span></div>'
                   for r, text, rel, s in rows)
    theme.html_block(f'<div class="fs-ranklist">{head}{body}</div>')


def go_to(page, **state):
    def callback():
        for key, value in state.items():
            st.session_state[key] = value
        st.session_state["came_from_presentation"] = True
        st.session_state["page"] = page
    return callback


def demo_button(label, page, query, models, key):
    if page == "Search":
        state = {"search_query": query, "search_models": models[0]}
    elif page == "Compare models":
        state = {"compare_query": query, "compare_models": list(models)}
    else:
        state = {"explorer_scenario": "All questions", "explorer_query": query}
    st.button(label, key=key, on_click=go_to(page, **state), icon=":material/open_in_new:")


def model_scores(row):
    return " · ".join(f"{theme.label(m)} {row[m]:.2f}" for m in theme.MODEL_ORDER if m in row)


# ----------------------------------------------------------------------------- sections
def s_intro(ctx):
    slide(1, "FinSearch: finding answers to personal-finance questions",
          "Given a question, rank the passages in a fixed collection that answer it. We retrieve and rank "
          "existing answers written by people. We do not generate new text.")
    cols = st.columns(3, gap="large")
    cards = (("The problem", "People ask finance questions in their own words. A good answer may already exist in a "
                             "large collection, but written with different words."),
             ("Information retrieval here", "Index 57,638 forum answers once. For every question, score each passage "
                                            "and return the best ones in order."),
             ("Why finance", "Real questions, specialist vocabulary (401k, IRA, ETF, cost basis) and a public "
                             "benchmark with relevance judgments, so results can be measured."))
    for column, (title, body), colour in zip(cols, cards, (theme.PRIMARY, theme.TEAL, theme.GOLD)):
        with column:
            theme.card(title, body, colour=colour)
    st.write("")
    st.markdown("**What we investigate**: which of five retrieval methods ranks relevant passages highest, and why.")
    theme.model_chips()


def s_dataset(ctx):
    slide(2, "Dataset: BEIR FiQA-2018", "FiQA-2018 is the financial question answering task included in BEIR, a "
                                        "standard collection of retrieval benchmarks.")
    summary = ctx.summary()
    if summary:
        from src.ui.views.dataset import split_chart
        theme.kpis([("passages (the corpus)", f"{summary['documents']:,}", "", False),
                    ("questions", f"{summary['total_queries']:,}", "", False),
                    ("relevance judgments", f"{sum(s['judgments'] for s in summary['splits'].values()):,}", "", False)])
        st.altair_chart(split_chart(summary, height=110), width="stretch")
        st.caption("Train 5,500 · dev 500 · test 648 questions. Dev chooses settings, test reports results, train "
                   "is unused because no model is trained.")
    analysis = ctx.artifact("analysis_test.json")
    example = (analysis or {}).get("judged_example")
    if example:
        left, right = st.columns([1, 1.4], gap="large")
        with left:
            st.markdown("**Query** (a real test question)")
            theme.query_banner(example["query"], f"query id {example['query_id']}")
            st.markdown(f"**Judgment**: query {example['query_id']}, passage {example['document_id']}, relevance "
                        f"{example['relevance']}")
        with right:
            st.markdown(f"**Document** (passage {example['document_id']})")
            theme.html_block(f'<div class="fs-card"><p>{theme.esc(example["passage"])}...</p></div>')


def s_architecture(ctx):
    slide(3, "System architecture", "Offline work happens once; online work happens for every question. The "
                                    "hybrids combine only BM25 and Dense.")
    st.graphviz_chart(diagrams.architecture(), width="stretch")
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.markdown("**Evaluation is a separate pipeline.** Benchmark questions go through the same models; only "
                    "then are the ranked lists compared with the relevance judgments.")
    with right:
        st.graphviz_chart(diagrams.evaluation(), width="stretch")


def s_preprocessing(ctx):
    slide(4, "Text preprocessing", "TF-IDF and BM25 match words, so the text is first turned into index terms. "
                                   "Questions and passages go through exactly the same steps.")
    sentence = "Investors are not paying taxes on their 401k contributions until retirement."
    pre = TextPreprocessor(DEFAULTS.preprocessing)
    steps = pre.steps(sentence)
    kept = set(steps["stopwords_removed"])

    def chips(tokens, cls=lambda t: ""):
        return "".join(f'<span class="fs-token {cls(t)}">{theme.esc(t)}</span>' for t in tokens)

    st.markdown(f'Example: *"{sentence}"*')
    stemmed = dict(zip(steps["stopwords_removed"], steps["final"]))
    theme.html_block(
        '<table style="border-collapse:collapse;width:100%">'
        f'<tr><td style="width:14rem;color:#56617A;padding:0.3rem 0">1. Tokenize and lowercase</td><td>{chips(steps["lowercased"])}</td></tr>'
        f'<tr><td style="color:#56617A;padding:0.3rem 0">2. Remove stopwords</td><td>'
        f'{chips(steps["lowercased"], lambda t: "" if t in kept else "drop")}</td></tr>'
        f'<tr><td style="color:#56617A;padding:0.3rem 0">3. Porter stemming</td><td>'
        f'{chips(steps["final"], lambda t: "changed" if t not in stemmed else "")}</td></tr></table>')
    st.caption("Stemming cuts words to a common stem (\"contributions\" to \"contribut\"). Lemmatization, also "
               "tested, maps words to dictionary forms instead (\"contributions\" to \"contribution\"). The original "
               "project used steps 1 only. Note that \"not\" is removed as a stopword.")
    ablation = ctx.artifact(f"preprocessing_ablation_dev_k1_{ORIGINAL_SETTINGS.bm25_k1}_b_{ORIGINAL_SETTINGS.bm25_b}.json")
    if not ablation:
        return missing("The preprocessing ablation", "python -m src.evaluation.presentation_experiments ablation")
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        frame = reports.ablation_frame(ablation)
        bars = frame[["TF-IDF nDCG@10", "BM25 nDCG@10"]].rename(columns=lambda c: c.split()[0])
        st.altair_chart(charts.grouped_config_bars(bars, ["TF-IDF", "BM25"], [theme.color("tfidf"), theme.color("bm25")],
                                                   "dev nDCG@10", height=300), width="stretch")
    with right:
        conf = ablation["configurations"]
        bullets([f"Selected: <b>stopwords + stemming</b>. BM25 dev nDCG@10 {conf['default']['bm25']['nDCG@10']:.3f} "
                 f"&rarr; {conf['stopwords+stemming']['bm25']['nDCG@10']:.3f}.",
                 f"Stemming shrinks the vocabulary from {conf['default']['vocabulary_size']:,} to "
                 f"{conf['stemming']['vocabulary_size']:,} terms, so \"invest\", \"investing\" and \"investment\" match.",
                 "Caution: the stopword list also drops \"not\", \"interest\" and \"amount\".",
                 "Dense gets the raw text: its encoder was trained on natural sentences."])


def s_tfidf(ctx):
    slide(5, "TF-IDF and the vector space model", "Each text becomes a sparse vector with one weight per word. "
                                                  "A passage scores high when it shares rare, specific words with the question.")
    ill = ctx.artifact("illustrations.json")
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.latex(r"w_{t,d}=\mathrm{tf}_{t,d}\times\mathrm{idf}_t,\qquad \mathrm{idf}_t=\ln\frac{1+N}{1+\mathrm{df}_t}+1")
        st.latex(r"\mathrm{score}(q,d)=\cos(\vec q,\vec d)=\frac{\vec q\cdot\vec d}{\lVert\vec q\rVert\,\lVert\vec d\rVert}")
        bullets(["<b>tf</b>: how often the word occurs in this passage.",
                 "<b>idf</b>: how rare the word is in the whole collection.",
                 "Vectors are mostly zeros (sparse); cosine compares their direction."])
    with right:
        if ill:
            frame = pd.DataFrame(ill["idf_examples"])
            chart = alt.Chart(frame).mark_bar(color=theme.color("tfidf")).encode(
                y=alt.Y("word:N", sort=list(frame["word"]), title=None),
                x=alt.X("idf_tfidf:Q", title="IDF in the FiQA corpus"),
                tooltip=["word", alt.Tooltip("df:Q", title="passages containing it"), alt.Tooltip("idf_tfidf:Q", format=".2f")])
            text = chart.mark_text(align="left", dx=4, color=theme.INK).encode(text=alt.Text("df:Q", format=","))
            st.altair_chart(charts.style(chart + text, 230), width="stretch")
            st.caption("Real counts: the number next to each bar is how many of the 57,638 passages contain the word. "
                       "\"the\" is almost everywhere, so it carries little weight.")
    st.markdown("**Worked example** (query: *refinance mortgage*)")
    toy = {"D1": "refinance your mortgage to lower the rate", "D2": "the mortgage rate and the mortgage term",
           "D3": "the bank sets the rate"}
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer()
    matrix = vec.fit_transform(toy.values())
    q = vec.transform(["refinance mortgage"])
    scores = (matrix @ q.T).toarray().ravel()
    st.dataframe(pd.DataFrame({"Passage": list(toy), "Text": list(toy.values()), "Cosine with query": scores})
                 .sort_values("Cosine with query", ascending=False), hide_index=True, width="stretch",
                 column_config={"Cosine with query": st.column_config.NumberColumn(format="%.3f")})
    illustrative()
    st.markdown("**Limitation**: only shared words count. A passage about *buying a house* gets nothing for a "
                "question about *purchasing a home*.")


def s_bm25(ctx):
    slide(6, "BM25", "BM25 ranks passages by matching query words. It rewards important words while limiting the "
                     "effect of repetition and accounting for passage length.")
    st.latex(r"\mathrm{score}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\cdot\frac{\mathrm{tf}\,(k_1+1)}{\mathrm{tf}+k_1\,(1-b+b\,|d|/\mathrm{avgdl})}")
    left, right = st.columns(2, gap="large")
    tf = [i / 4 for i in range(0, 41)]
    with left:
        rows = [{"tf": t, "weight": t * (k1 + 1) / (t + k1) if t else 0.0, "curve": f"k1 = {k1}"}
                for k1 in (0.5, DEFAULTS.bm25_k1, ORIGINAL_SETTINGS.bm25_k1, 3.0) for t in tf]
        rows += [{"tf": t, "weight": t, "curve": "TF-IDF (no limit)"} for t in tf if t <= 4]
        st.altair_chart(charts.line_chart(pd.DataFrame(rows), "tf", "weight", "curve", x_title="times the word appears (tf)",
                                          y_title="term weight", height=250,
                                          colors=["#F7B58C", "#f47230", "#B84F18", "#6B2A08", "#257de0"]), width="stretch")
        st.caption("Term frequency saturation: k1 controls how fast repeated words stop adding (illustrative "
                   "curves of the formula, average-length passage).")
    with right:
        ratio = [0.25 + i * 0.125 for i in range(0, 23)]
        rows = [{"length": r, "weight": 3 * (DEFAULTS.bm25_k1 + 1) / (3 + DEFAULTS.bm25_k1 * (1 - b + b * r)),
                 "curve": f"b = {b}"} for b in (0.0, DEFAULTS.bm25_b, ORIGINAL_SETTINGS.bm25_b, 1.0) for r in ratio]
        st.altair_chart(charts.line_chart(pd.DataFrame(rows), "length", "weight", "curve",
                                          x_title="passage length / average length", y_title="weight of tf = 3",
                                          height=250, colors=["#C9D1D8", "#f47230", "#B84F18", "#6B2A08"]), width="stretch")
        st.caption("Length normalization: with larger b, the same 3 matches count less in a long passage.")
    grid = ctx.artifact("bm25_grid_dev.json")
    if not grid:
        return missing("The BM25 grid search", "python -m src.evaluation.presentation_experiments bm25-grid")
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        st.altair_chart(charts.param_heatmap(reports.bm25_grid_frame(grid), "b", "k1", "nDCG@10",
                                             chosen=(grid["best"]["b"], grid["best"]["k1"]),
                                             original=(grid["original"]["b"], grid["original"]["k1"]), height=260),
                        width="stretch")
    with right:
        bullets([f"Original k1 = {grid['original']['k1']}, b = {grid['original']['b']}: the rank_bm25 library "
                 "defaults, not chosen for FiQA.",
                 f"30 combinations on the 500 dev questions. Best: k1 = {grid['best']['k1']}, b = {grid['best']['b']} "
                 f"(red), dev nDCG@10 {grid['best']['metrics']['nDCG@10']:.4f}.",
                 f"Gain over the defaults: {grid['improvement']:+.4f}. Small: the defaults were already near the top.",
                 "b = 0 (no length normalization) is clearly worst."])


def s_dense(ctx):
    slide(7, "Dense retrieval", "A pretrained encoder maps text to a vector that captures meaning. Similar "
                                "meanings get nearby vectors, even with different words.")
    ill = ctx.artifact("illustrations.json")
    if not ill:
        return missing("The embedding illustrations", "python -m src.evaluation.presentation_experiments analysis")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown(f'**Query**: *"{ill["query"]}"*')
        frame = pd.DataFrame([{"Passage": p["text"], "Shared index terms": ", ".join(p["shared_terms"]) or "none",
                               "MiniLM cosine": p["cosine"]} for p in ill["pairs"]])
        st.dataframe(frame, hide_index=True, width="stretch",
                     column_config={"MiniLM cosine": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
        st.caption("Constructed sentences; cosines computed with the real MiniLM model. The mortgage sentence shares "
                   "no word with the query but is closest in meaning. Keyword models would prefer the warranty sentence.")
        bullets([f"Model: all-MiniLM-L6-v2, pretrained. We do not train it.",
                 f"{ill['embedding_dimensions']} numbers per text: fixed by the model architecture.",
                 f"Input limit: {ill['max_seq_length']} word pieces; longer passages are truncated.",
                 "Passage embeddings are computed once (about 41 minutes on CPU) and cached on disk."])
    with right:
        proj = pd.DataFrame(ill["projection"])
        points = alt.Chart(proj).mark_circle(size=110).encode(
            x=alt.X("x:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
            y=alt.Y("y:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
            color=alt.Color("topic:N", scale=alt.Scale(range=["#f47230", "#00b894", "#257de0"]), title=None),
            tooltip=["text:N", "topic:N"])
        labels = points.mark_text(align="left", dx=8, fontSize=11, color=theme.INK).encode(text="text:N")
        st.altair_chart(charts.style(points + labels, 360), width="stretch")
        st.caption(ill["projection_note"] + " Phrases about the same topic land together.")


def s_rrf(ctx):
    k = DEFAULTS.rrf_k
    slide(8, "Reciprocal Rank Fusion", "BM25 and Dense find different passages. RRF combines their "
                                               "ranked lists using only positions, never raw scores.")
    st.latex(rf"\mathrm{{RRF}}(d)=\frac{{1}}{{k+\mathrm{{rank}}_{{\mathrm{{BM25}}}}(d)}}+\frac{{1}}{{k+\mathrm{{rank}}_{{\mathrm{{Dense}}}}(d)}},\qquad k={k}")
    bm25, dense = ["D3", "D1", "D5", "D2"], ["D1", "D4", "D2", "D6"]
    fused = {}
    for lst in (bm25, dense):
        for r, d in enumerate(lst, 1):
            fused[d] = fused.get(d, 0.0) + 1 / (k + r)
    cols = st.columns([1, 1, 1.4], gap="large")
    with cols[0]:
        ranklist([(r, d, False, f"1/({k}+{r}) = {1 / (k + r):.3f}") for r, d in enumerate(bm25, 1)], "BM25 list")
    with cols[1]:
        ranklist([(r, d, False, f"1/({k}+{r}) = {1 / (k + r):.3f}") for r, d in enumerate(dense, 1)], "Dense list")
    with cols[2]:
        order = sorted(fused, key=lambda d: (-fused[d], d))
        ranklist([(i, d, False, f"{fused[d]:.3f}") for i, d in enumerate(order, 1)], "Fused (sum)")
    illustrative()
    tuning = resources.tuning(ctx.output_dir)
    left, right = st.columns([1.3, 1], gap="large")
    if tuning and "depths" in tuning:
        _, rrf = reports.tuning_curves(tuning)
        single = tuning["dev_single_models"]
        with left:
            st.altair_chart(charts.simple_curve(rrf, "rrf_k", "nDCG@10", color=theme.color("hybrid_rrf"),
                                                x_title="RRF constant k (log scale)", y_title="dev nDCG@10",
                                                chosen=tuning["chosen"]["rrf_k"], log_x=True, height=240,
                                                references={"Dense alone": (single["dense"]["nDCG@10"], theme.color("dense")),
                                                            "BM25 alone": (single["bm25"]["nDCG@10"], theme.color("bm25"))}),
                            width="stretch")
    with right:
        bullets(["D1 wins: it is near the top of <b>both</b> lists.",
                 "Small k: the top ranks dominate. Large k: all ranks count more equally (k = 60 is the common default).",
                 f"Tried k from 1 to 200 on dev; k = {k} was best."])


def s_weighted(ctx):
    a = DEFAULTS.hybrid_alpha
    slide(9, "Weighted Score Fusion", "BM25 scores are unbounded (here up to about 30); cosine scores lie "
                                              "between -1 and 1. They cannot be added directly, so each list is "
                                              "first rescaled to 0..1.")
    st.latex(rf"\hat s(d)=\frac{{s(d)-\min s}}{{\max s-\min s}},\qquad \mathrm{{score}}(d)={a}\,\hat s_{{\mathrm{{BM25}}}}(d)+{1 - a:.1f}\,\hat s_{{\mathrm{{Dense}}}}(d)")
    bm25 = {"D3": 14.2, "D1": 11.0, "D5": 6.3, "D2": 4.1}
    dense = {"D1": 0.71, "D4": 0.66, "D2": 0.58, "D6": 0.49}

    def mm(scores):
        lo, hi = min(scores.values()), max(scores.values())
        return {d: (v - lo) / (hi - lo) for d, v in scores.items()}

    nb, nd = mm(bm25), mm(dense)
    docs = sorted(set(bm25) | set(dense))
    rows = [{"Passage": d, "BM25 raw": bm25.get(d), "BM25 normalized": nb.get(d, 0.0), "Dense raw": dense.get(d),
             "Dense normalized": nd.get(d, 0.0), "BM25 part": a * nb.get(d, 0.0), "Dense part": (1 - a) * nd.get(d, 0.0)}
            for d in docs]
    frame = pd.DataFrame(rows)
    frame["Total"] = frame["BM25 part"] + frame["Dense part"]
    frame = frame.sort_values("Total", ascending=False)
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.dataframe(frame, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.2f") for c in frame.columns if c != "Passage"})
        illustrative()
    with right:
        long = frame.melt(id_vars="Passage", value_vars=["BM25 part", "Dense part"], var_name="Part", value_name="Value")
        chart = alt.Chart(long).mark_bar(height=20).encode(
            y=alt.Y("Passage:N", sort=list(frame["Passage"]), title=None),
            x=alt.X("Value:Q", stack="zero", title=f"fused score (alpha = {a})"),
            color=alt.Color("Part:N", scale=alt.Scale(domain=["BM25 part", "Dense part"],
                                                      range=[theme.color("bm25"), theme.color("dense")]), title=None),
            tooltip=["Passage", "Part", alt.Tooltip("Value:Q", format=".3f")])
        st.altair_chart(charts.style(chart, 220), width="stretch")
    tuning = resources.tuning(ctx.output_dir)
    if tuning and "depths" in tuning:
        weighted, _ = reports.tuning_curves(tuning)
        single = tuning["dev_single_models"]
        left, right = st.columns([1.3, 1], gap="large")
        with left:
            st.altair_chart(charts.simple_curve(weighted, "alpha", "nDCG@10", color=theme.color("hybrid_weighted"),
                                                x_title="BM25 weight alpha", y_title="dev nDCG@10",
                                                chosen=tuning["chosen"]["hybrid_alpha"], height=240,
                                                references={"Dense alone": (single["dense"]["nDCG@10"], theme.color("dense")),
                                                            "BM25 alone": (single["bm25"]["nDCG@10"], theme.color("bm25"))}),
                            width="stretch")
        with right:
            bullets([f"alpha from 0 to 1 in steps of 0.05 on dev; best alpha = {tuning['chosen']['hybrid_alpha']}.",
                     "alpha = 0 is Dense alone; alpha = 1 is BM25 alone.",
                     "Unlike RRF, a weaker model can get a smaller say.",
                     f"Each model passes its top {tuning['chosen']['fusion_candidate_k']} candidates (depth chosen on dev)."])


def s_comparison(ctx):
    slide(10, "Five methods side by side", "Then a live demonstration on real test questions.")
    st.dataframe(pd.DataFrame([
        {"Method": "TF-IDF", "Principle": "vector space model", "Relevance from": "shared words weighted by rarity",
         "Strength": "simple, fast, transparent", "Limitation": "no synonyms; repetition unbounded"},
        {"Method": "BM25", "Principle": "probabilistic keyword model", "Relevance from": "IDF x saturating tf, length-normalized",
         "Strength": "strong keyword baseline", "Limitation": "still needs shared words"},
        {"Method": "Dense", "Principle": "pretrained sentence embeddings", "Relevance from": "cosine of meaning vectors",
         "Strength": "handles paraphrases", "Limitation": "weaker on exact terms; not interpretable per word"},
        {"Method": "Hybrid RRF", "Principle": "rank fusion", "Relevance from": "1/(k + rank) from both lists",
         "Strength": "no score scaling needed", "Limitation": "equal vote for both models"},
        {"Method": "Hybrid Weighted", "Principle": "score fusion", "Relevance from": "alpha x BM25 + (1 - alpha) x Dense, normalized",
         "Strength": "tunable balance", "Limitation": "needs tuning; sensitive to score outliers"}]),
        hide_index=True, width="stretch")
    analysis = ctx.artifact("analysis_test.json")
    demo = (analysis or {}).get("demo_queries", {})
    if not demo:
        return missing("Verified demo questions", "python -m src.evaluation.presentation_experiments analysis")
    st.markdown("**Live demo questions** (verified on the final saved test rankings; scores are nDCG@10)")
    titles = {"lexical": "Keywords win", "semantic": "Meaning wins", "hybrid": "Fusion wins"}
    cols = st.columns(3, gap="large")
    for column, key in zip(cols, ("lexical", "semantic", "hybrid")):
        row = demo.get(key)
        if not row:
            continue
        with column:
            st.markdown(f"**{titles[key]}**")
            winner = {"lexical": "bm25", "semantic": "dense", "hybrid": "hybrid_weighted"}.get(key)
            theme.query_banner(row["text"], model_scores(row), colour=theme.color(winner) if winner else None)
            demo_button("Open in Compare models", "Compare models", row["text"], ("bm25", "dense", "hybrid_weighted"),
                        key=f"demo_{key}")
            if key == "hybrid":
                demo_button("Explain the top result in Search", "Search", row["text"], ("hybrid_weighted",),
                            key="demo_explain")


def s_metrics(ctx):
    slide(11, "Evaluation metrics", "One ranked list, six measures. Relevant passages are marked. nDCG@10 is "
                                    "our main metric because it rewards relevant passages near the top.")
    total = 4
    a_rel, b_rel = {1, 3, 6}, {6, 8, 10}

    def measures(rel):
        p = len(rel) / 10
        r = len(rel) / total
        f1 = 2 * p * r / (p + r)
        rr = 1 / min(rel)
        ap = sum(sum(1 for x in rel if x <= i) / i for i in sorted(rel)) / total
        dcg = sum(1 / math.log2(i + 1) for i in rel)
        idcg = sum(1 / math.log2(i + 1) for i in range(1, min(total, 10) + 1))
        return {"P@10": p, "R@10": r, "F1@10": f1, "MRR@10": rr, "AP@10": ap, "nDCG@10": dcg / idcg}

    cols = st.columns([1, 1, 1.5], gap="large")
    with cols[0]:
        ranklist([(i, f"passage {i}", i in a_rel, "") for i in range(1, 11)], "Ranking A")
    with cols[1]:
        ranklist([(i, f"passage {i}", i in b_rel, "") for i in range(1, 11)], "Ranking B")
    with cols[2]:
        table = pd.DataFrame({"Ranking A": measures(a_rel), "Ranking B": measures(b_rel)})
        st.dataframe(table, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.3f")
                                                             for c in table.columns})
        st.caption("4 passages are relevant in total; each ranking finds 3. Precision, recall and F1 are equal; "
                   "MRR, MAP and nDCG are higher for A because its relevant passages come earlier.")
    illustrative()
    bullets(["<b>Precision@k</b>: share of the top k that is relevant. <b>Recall@k</b>: share of all relevant found.",
             "<b>MRR</b>: 1 / rank of the first relevant passage. <b>MAP</b>: precision averaged at each relevant position.",
             "<b>nDCG@k</b>: each relevant passage counts 1 / log2(rank + 1), divided by the best possible score."])


def s_method(ctx):
    slide(12, "Experimental methodology", "Settings are chosen on dev questions, frozen, and only then evaluated "
                                          "on test questions.")
    st.graphviz_chart(diagrams.experiment_workflow(), width="stretch")
    rows = [r for r in provenance.rows() if r["Parameter"] in (
        "Lexical preprocessing", "BM25 k1", "BM25 b", "Embedding dimensions", "Encoding batch size", "RRF constant k",
        "Weighted fusion alpha", "Candidate depth", "BM25 epsilon", "Dense model")]
    st.dataframe(pd.DataFrame(rows)[["Parameter", "Original", "Final", "Source", "Selection"]].astype(str),
                 hide_index=True, width="stretch")
    st.caption("Significance: paired randomization test on per-question nDCG@10 (10,000 sign flips, seed 0) with "
               "Holm correction. 95% bootstrap intervals over questions. The original test results had already "
               "been seen, so the new test run is a follow-up evaluation.")


def s_results(ctx):
    report = ctx.report()
    if report is None:
        slide(13, "Final results")
        return missing("The final test report", "python -m src.evaluation.run_baselines --split test --output-dir outputs/presentation")
    slide(13, "Final results", f"{report['split'].capitalize()} split, {report['evaluated_queries']} questions, all "
                         f"{report['documents']:,} passages.")
    head = reports.headline(report)
    analysis = ctx.artifact("analysis_test.json")
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        if analysis and analysis.get("bootstrap"):
            rows = [{"Model": theme.label(m), **v} for m, v in analysis["bootstrap"].items()]
            st.altair_chart(charts.interval_chart(rows, "nDCG@10", height=230), width="stretch")
        else:
            st.altair_chart(charts.ranked_bars({theme.label(m): v for m, v in head["scores"].items()}, "nDCG@10"),
                            width="stretch")
        table = reports.metrics_table(report, 10)[["Precision", "Recall", "MRR", "MAP", "nDCG"]]
        table = table.rename(columns=lambda c: f"{c}@10")
        table["Recall@100"] = reports.curve_table(report, "Recall").loc[100] if 100 in report["k_values"] else None
        st.dataframe(table.style.format("{:.3f}"), width="stretch")
    with right:
        if analysis and analysis.get("original_vs_final"):
            from src.ui.views.dashboard import original_vs_final
            st.markdown("**Original project versus tuned settings** (test)")
            st.dataframe(original_vs_final(analysis, ("nDCG@10",)), width="stretch")
        sig = analysis.get("significance") if analysis else None
        if sig:
            same = [f"{theme.label(r['a'])} vs {theme.label(r['b'])} (Holm p = {r['p_holm']:.3f})"
                    for r in sig if not r["significant_holm"]]
            bullets([f"Best: <b>{theme.label(head['best'])}</b>, nDCG@10 {head['best_score']:.3f}.",
                      f"{sum(r['significant_holm'] for r in sig)} of {len(sig)} pairwise differences are significant "
                      "after Holm correction." + (" Not separable: " + "; ".join(same) + "." if same else "")])
    latency = ctx.artifact("latency_test.json")
    if latency:
        names = [m for m in theme.MODEL_ORDER if m in latency["models"]]
        st.markdown(f"**Mean query latency** (ms, warmed up, {latency['repeats']} runs over the test questions)")
        st.altair_chart(charts.ranked_bars({theme.label(m): latency["models"][m]["mean_ms"] for m in names},
                                           "milliseconds", fmt=".1f", height=200), width="stretch")
        st.caption("Dense is fast because passage embeddings are precomputed; each question needs one encoder pass "
                   "and one matrix product. Hybrids pay for both components.")


def s_errors(ctx):
    slide(14, "Error analysis", "Averages hide where each model succeeds and fails.")
    analysis = ctx.artifact("analysis_test.json")
    if not analysis:
        return missing("The error analysis", "python -m src.evaluation.presentation_experiments analysis")
    fail = analysis["failures"]
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        order = ["success", "ranking", "candidate"]
        labels = {"success": "relevant in top 10", "ranking": "ranking failure (11 to 100)",
                  "candidate": "retrieval failure (not in top 100)"}
        frame = pd.DataFrame({theme.label(m): {labels[k]: v[k] for k in order} for m, v in fail["per_model"].items()}).T
        st.altair_chart(charts.stacked_share(frame, [labels[k] for k in order], ["#1E7B45", "#D9A93B", "#C0392B"],
                                             "share of test questions", height=220), width="stretch")
    with right:
        bullets([f"<b>{fail['no_model_top10']}</b> of {analysis['evaluated_queries']} questions: no model puts a "
                 f"judged relevant passage in its top 10 (original settings: {fail['no_model_top10_original_run']}).",
                 f"<b>{fail['no_model_top100']}</b> of them: not even in any top 100.",
                 "Ranking failure: found, but too low. Retrieval failure: not found at all.",
                 "FiQA judgments are incomplete, so some misses may be unjudged good answers."])
    examples = []
    for title, key in (("Keywords win", "BM25 beats Dense by >= 0.3"), ("Meaning wins", "Dense beats BM25 by >= 0.3"),
                       ("Fusion helps", "Weighted fusion beats both components by >= 0.1"),
                       ("Fusion hurts", "Weighted fusion below its best component by >= 0.2"),
                       ("Everyone fails", "Every model misses the top 10")):
        block = analysis["scenarios"].get(key)
        if block and block["examples"]:
            ex = block["examples"][0]
            examples.append({"Pattern": title, "Questions": block["count"], "Example": ex["text"],
                             **{theme.label(m): ex[m] for m in theme.MODEL_ORDER}})
    st.dataframe(pd.DataFrame(examples), hide_index=True, width="stretch", column_config={
        theme.label(m): st.column_config.NumberColumn(format="%.2f") for m in theme.MODEL_ORDER})
    st.caption("Scores are per-question nDCG@10 on the final test run. Examples are the shortest question in each group.")
    low = analysis["categories"].get("low keyword overlap (< 50%)")
    if low:
        st.markdown(f"On the {low['queries']} questions whose relevant passages share less than half of the query's "
                    f"words, BM25 averages {low['bm25']:.2f} and Dense {low['dense']:.2f}: this is vocabulary mismatch.")
    fails = analysis["demo_queries"].get("all_fail")
    if fails:
        demo_button(f'Open "{fails["text"]}" in the Query explorer', "Query explorer", fails["query_id"], (), "demo_fail")


def s_concepts(ctx):
    slide(15, "Course concepts covered", "What we implemented, and where.")
    rows = [
        ("Tokenization, lowercasing", "implemented", "src/preprocessing.py"),
        ("Stopword removal, stemming, lemmatization", "implemented and compared (ablation)", "src/preprocessing.py"),
        ("Inverted index (postings, df)", "implemented for BM25 scoring", "src/base_models/bm25.py"),
        ("Vector space model, TF-IDF, cosine similarity", "implemented", "src/base_models/tfidf.py"),
        ("Probabilistic retrieval (BM25)", "implemented, k1 and b tuned", "src/base_models/bm25.py"),
        ("Embedding-based (dense) retrieval", "implemented with a pretrained encoder", "src/base_models/dense.py"),
        ("Hybrid retrieval (RRF, score fusion)", "implemented and tuned", "src/base_models/hybrid.py"),
        ("Test collections and relevance judgments", "used (BEIR FiQA-2018)", "src/data_loader.py"),
        ("Precision, Recall, F1, MRR, MAP, nDCG", "implemented", "src/evaluation/metrics.py"),
        ("Dev/test separation, hyperparameter tuning", "implemented", "src/evaluation/presentation_experiments.py"),
        ("Significance testing, confidence intervals", "implemented", "src/evaluation/analysis.py"),
        ("Boolean retrieval, PageRank, index compression, learning to rank, RAG", "not part of this project", "-"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Concept", "Status", "Where"]), hide_index=True, width="stretch")


def s_conclusion(ctx):
    slide(16, "Conclusion and limitations")
    report = ctx.report()
    head = reports.headline(report) if report else None
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**What we found**")
        items = []
        if head:
            s = head["scores"]
            items += [f"Dense ({s['dense']:.3f}) far outperforms keyword models (BM25 {s['bm25']:.3f}, TF-IDF {s['tfidf']:.3f}) "
                      "on FiQA, because questions and answers often use different words.",
                      f"Combining BM25 with Dense helps: Weighted {s['hybrid_weighted']:.3f}, RRF {s['hybrid_rrf']:.3f}.",
                      "Tuning on dev helped BM25 mostly through preprocessing; k1 and b changed little."]
        latency = ctx.artifact("latency_test.json")
        lat = (latency or {}).get("models", {})
        if "bm25" in lat and "bm25_rank_bm25" in lat:
            items.append(f"The inverted index made BM25 about {lat['bm25_rank_bm25']['mean_ms'] / lat['bm25']['mean_ms']:.0f} "
                         "times faster than rank_bm25, with identical scores.")
        else:
            items.append("The inverted index gives BM25 scores identical to rank_bm25, much faster.")
        items += [
                  "Per question, every model still has clear wins and losses."]
        bullets(items)
    with right:
        st.markdown("**Limitations**")
        bullets(["One dataset; results may not transfer to other domains.",
                 "Pretrained encoder, not adapted to finance; passages truncated at 256 word pieces.",
                 "Incomplete relevance judgments; 500 dev questions for tuning.",
                 "Latency measured on one laptop CPU."])
        st.markdown("**Future work**")
        bullets(["Fine-tune the encoder on the FiQA training questions.",
                 "Re-rank the fused top candidates with a cross-encoder.",
                 "Approximate nearest-neighbour search for larger collections."])
    st.write("")
    st.markdown("**Thank you.** Questions are welcome; the live app stays open for follow-up demonstrations.")


SECTIONS = (
    ("Introduction and objective", s_intro), ("Dataset", s_dataset), ("System architecture", s_architecture),
    ("Text preprocessing", s_preprocessing), ("TF-IDF", s_tfidf), ("BM25", s_bm25), ("Dense retrieval", s_dense),
    ("Hybrid RRF", s_rrf), ("Hybrid Weighted Score Fusion", s_weighted),
    ("Retrieval comparison and live demo", s_comparison), ("Evaluation metrics", s_metrics),
    ("Experimental methodology", s_method), ("Final results", s_results), ("Error analysis", s_errors),
    ("Course concepts covered", s_concepts), ("Conclusion and limitations", s_conclusion),
)
TITLES = [f"{i}. {t}" for i, (t, _) in enumerate(SECTIONS, 1)]


def _set(index):
    st.session_state[STATE] = max(0, min(len(SECTIONS) - 1, index))
    st.session_state["presentation_select"] = TITLES[st.session_state[STATE]]


def _picked():
    st.session_state[STATE] = TITLES.index(st.session_state["presentation_select"])


def _nav(position, index):
    left, middle, right = st.columns([1, 4, 1], vertical_alignment="center")
    with left:
        st.button("Previous", key=f"prev_{position}", disabled=index == 0, on_click=_set, args=(index - 1,),
                  icon=":material/chevron_left:", width="stretch")
    with right:
        st.button("Next", key=f"next_{position}", disabled=index == len(SECTIONS) - 1, on_click=_set,
                  args=(index + 1,), icon=":material/chevron_right:", width="stretch")
    return middle


def render(data_dir, output_dir):
    index = st.session_state.get(STATE, 0)
    st.session_state["presentation_select"] = TITLES[index]
    st.session_state["came_from_presentation"] = False
    middle = _nav("top", index)
    with middle:
        st.selectbox("Section", TITLES, key="presentation_select", on_change=_picked, label_visibility="collapsed")
    progress(index)
    ctx = Context(data_dir, output_dir)
    try:
        SECTIONS[index][1](ctx)
    except Exception as exc:  # a missing or malformed artifact must never end the presentation
        st.error(f"This section could not be drawn: {type(exc).__name__}: {exc}")
    st.write("")
    _nav("bottom", index)
