"""Evaluation dashboard: every number is read from saved reports and experiment files."""
import json
import pandas as pd
import streamlit as st
from config import DEFAULTS, ORIGINAL_SETTINGS
from src.evaluation.metrics import FAMILIES
from src.ui import charts, provenance, resources, theme
from src.ui import report_service as reports

OUTCOME_COLORS = ["#1E7B45", "#D9A93B", "#C0392B"]


def _empty_state(output_dir):
    theme.note("No benchmark report found yet. Run the evaluation, then reload this page.", "info")
    st.code("python -m src.evaluation.run_baselines --split test --output-dir outputs/presentation", language="bash")
    st.caption(f"The dashboard reads baseline_eval.json from {output_dir}.")


def render(data_dir, output_dir):
    theme.page_header("Evaluation", "Retrieval quality on the held-out judged questions, the dev experiments "
                                    "that chose the settings, and where each model fails.")
    try:
        report = resources.report(output_dir)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        st.error(f"Cannot read the benchmark report: {exc}")
        return
    if report is None:
        _empty_state(output_dir)
        return

    ok = reports.successful_models(report)
    theme.kpis([("dataset", report["dataset"].upper(), f"{report['split']} split", False),
                ("judged questions", f"{report['evaluated_queries']:,}", "", False),
                ("passages", f"{report['documents']:,}", "full corpus, exact search", False),
                ("models evaluated", f"{len(ok)}", f"of {len(report['models'])}", False)])
    if report["mode"] != "full-split-full-corpus":
        st.warning(f"Smoke run, not a full test-set result. Mode {report['mode']}: only "
                   f"{report['evaluated_queries']} queries were evaluated, against the full corpus.")
    for row in reports.unavailable_models(report):
        st.warning(f"{row['model']}: {row['status']}. {row['reason']}. No metrics are shown for it "
                   "(it is left out rather than shown as zero).")
    if not ok:
        st.error("No model completed successfully in this run, so there are no metrics to compare.")
        return

    tabs = st.tabs(["Results", "Across cutoffs", "Significance", "Tuning (dev)", "Efficiency", "Error analysis",
                    "Provenance"])
    with tabs[0]:
        _quality(report, output_dir)
    with tabs[1]:
        _cutoffs(report)
    with tabs[2]:
        _significance(report, output_dir)
    with tabs[3]:
        _tuning(output_dir)
    with tabs[4]:
        _efficiency(report, output_dir)
    with tabs[5]:
        _errors(report, output_dir)
    with tabs[6]:
        _provenance(report)


def _quality(report, output_dir):
    ks = report["k_values"]
    cutoff = theme.segmented("Cutoff k", ks, default=reports.default_cutoff(report), key="dash_cutoff",
                             format_func=lambda k: f"@{k}")
    table = reports.metrics_table(report, cutoff)
    st.dataframe(table.style.format("{:.4f}").highlight_max(axis=0, props="font-weight:700; color:#3346C2;"),
                 width="stretch")
    st.caption(f"Binary relevance, averaged over {report['evaluated_queries']} questions. Best value per column "
               "in blue.")
    st.altair_chart(charts.grouped_bars(table.T.rename_axis("Metric"), "Metric", f"Score @{cutoff}",
                                        y_domain=[0, 1]), width="stretch")
    analysis = analysis_for(report, output_dir)
    if analysis:
        theme.section("How certain are these averages?", "95% bootstrap intervals for nDCG@10: the queries are "
                                                         "resampled 10,000 times.")
        rows = [{"Model": theme.label(m), **v} for m, v in analysis["bootstrap"].items()]
        st.altair_chart(charts.interval_chart(rows, "nDCG@10"), width="stretch")
        st.caption("Overlapping intervals do not by themselves prove two models are equal; the paired test in "
                   "the Significance tab compares models on the same questions, which is more sensitive.")
        if analysis.get("original_vs_final"):
            theme.section("Original project versus this version", "Same test questions. Only the dev-selected "
                                                                  "settings differ (see the Tuning tab).")
            st.dataframe(original_vs_final(analysis), width="stretch")


def analysis_for(report, output_dir):
    """The saved analysis, only if it describes exactly this report."""
    analysis = resources.artifact(str(output_dir), "analysis_test.json")
    if analysis and analysis.get("source_created_at_utc") == report.get("created_at_utc"):
        return analysis
    return None


def original_vs_final(analysis, metrics=("nDCG@10", "MAP@10", "Recall@100")):
    rows = {}
    for model in theme.MODEL_ORDER:
        block = analysis["original_vs_final"].get(model)
        if not block:
            continue
        row = {}
        for metric in metrics:
            row[f"{metric} original"] = block[metric]["original"]
            row[f"{metric} final"] = block[metric]["final"]
            row[f"{metric} change"] = block[metric]["final"] - block[metric]["original"]
        rows[theme.label(model)] = row
    frame = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Model")
    return frame.style.format("{:.4f}").format("{:+.4f}", subset=[c for c in frame.columns if c.endswith("change")])


def _cutoffs(report):
    family = theme.segmented("Metric", FAMILIES, default="nDCG", key="dash_family")
    st.altair_chart(charts.cutoff_lines(reports.curve_table(report, family), family), width="stretch")
    st.caption("As k grows, precision falls and recall rises.")
    with st.expander("Every metric at every cutoff"):
        st.dataframe(reports.full_metrics_table(report).style.format("{:.4f}"), width="stretch")


def _significance(report, output_dir):
    options = [f"{f}@10" for f in ("nDCG", "MAP", "MRR", "Recall", "Precision")
               if f"{f}@10" in reports.successful_models(report)[0]["metrics"]]
    if not options:
        st.info("Significance testing needs the @10 cutoff in the report.")
        return
    metric = theme.segmented("Per-query metric", options, default=options[0], key="dash_sig_metric")
    table = resources.significance(output_dir, metric, resources.stamp(output_dir))
    if table.empty:
        st.info("Significance needs at least two successful models with per-query results.")
        return
    st.markdown("Could a difference be luck of which questions were sampled? Paired randomization test on "
                f"per-question {metric}, 10,000 random sign flips per pair. Holm correction accounts for "
                "running all pairwise comparisons at once.")
    bonferroni = [c for c in table.columns if c.startswith("Bonferroni")][0]
    shown = table.drop(columns=["A", "B", bonferroni])
    st.dataframe(shown, hide_index=True, width="stretch", column_config={
        "Difference (A - B)": st.column_config.NumberColumn(format="%+.4f"),
        "Relative difference": st.column_config.NumberColumn(format="percent"),
        "p-value": st.column_config.NumberColumn(format="%.4f"),
        "Holm p": st.column_config.NumberColumn(format="%.4f"),
        f"A {metric}": st.column_config.NumberColumn(format="%.4f"),
        f"B {metric}": st.column_config.NumberColumn(format="%.4f"),
        "Significant (p < 0.05)": st.column_config.CheckboxColumn(),
        "Significant after Holm": st.column_config.CheckboxColumn()})
    st.caption("The smallest possible p-value with 10,000 permutations is about 0.0001. A non-significant "
               "result means the data cannot separate the two models; it does not prove they are equal.")
    st.markdown("**Per-question wins and losses**")
    st.altair_chart(charts.win_tie_loss(table), width="stretch")
    st.caption("Ties are common: on many questions both models score 0 or find the same passage at the same rank.")


def _tuning(output_dir):
    out = str(output_dir)
    ablation = resources.artifact(out, f"preprocessing_ablation_dev_k1_{ORIGINAL_SETTINGS.bm25_k1}_b_"
                                       f"{ORIGINAL_SETTINGS.bm25_b}.json")
    grid = resources.artifact(out, "bm25_grid_dev.json")
    tuning = resources.tuning(out)
    if not (ablation or grid or tuning):
        theme.note("No dev experiments found. Run <code>python -m src.evaluation.presentation_experiments</code> "
                   "(see its help for the steps).", "info")
        return
    theme.note("All settings below were chosen on the 500 dev questions and frozen before the test run.", "info")
    if ablation:
        theme.section("1. Preprocessing ablation", f"Dev nDCG@10 at the original k1 = {ablation['bm25_k1']}, "
                                                   f"b = {ablation['bm25_b']}. Chosen: {ablation['chosen']}.")
        frame = reports.ablation_frame(ablation)
        bars = frame[["TF-IDF nDCG@10", "BM25 nDCG@10"]].rename(columns=lambda c: c.split()[0])
        st.altair_chart(charts.grouped_config_bars(bars, ["TF-IDF", "BM25"], [theme.color("tfidf"), theme.color("bm25")],
                                                   "dev nDCG@10"), width="stretch")
        with st.expander("Full ablation table"):
            st.dataframe(frame.style.format({c: "{:.4f}" for c in frame.columns if "@" in c} |
                                            {"Mean document tokens": "{:.1f}", "BM25 index (MB)": "{:.1f}",
                                             "BM25 query (ms)": "{:.1f}", "Vocabulary": "{:,}"}), width="stretch")
            st.caption("The scikit-learn stopword list also removes these words: "
                       + ", ".join(ablation["removed_finance_and_negation_words"]) + ".")
    if grid:
        best, original = grid["best"], grid["original"]
        theme.section("2. BM25 k1 and b", f"Best dev nDCG@10 {best['metrics']['nDCG@10']:.4f} at k1 = {best['k1']}, "
                                          f"b = {best['b']} (red outline). Original k1 = {original['k1']}, "
                                          f"b = {original['b']} (dashed) scores {original['metrics']['nDCG@10']:.4f}.")
        frame = reports.bm25_grid_frame(grid)
        st.altair_chart(charts.param_heatmap(frame, "b", "k1", "nDCG@10", chosen=(best["b"], best["k1"]),
                                             original=(original["b"], original["k1"])), width="stretch")
        st.caption(f"Gain from tuning: {grid['improvement']:+.4f}. The top of the surface is flat, so the "
                   "library defaults were already close. b = 0 (no length normalization) is clearly worse.")
    if tuning and "depths" in tuning:
        chosen = tuning["chosen"]
        single = tuning["dev_single_models"]
        theme.section("3. Fusion settings", f"Candidate depth {chosen['fusion_candidate_k']}: weighted alpha = "
                                            f"{chosen['hybrid_alpha']}, RRF k = {chosen['rrf_k']}.")
        weighted, rrf = reports.tuning_curves(tuning)
        refs = {"Dense alone": (single["dense"]["nDCG@10"], theme.color("dense")),
                "BM25 alone": (single["bm25"]["nDCG@10"], theme.color("bm25"))}
        left, right = st.columns(2, gap="large")
        with left:
            st.altair_chart(charts.simple_curve(weighted, "alpha", "nDCG@10", color=theme.color("hybrid_weighted"),
                                                x_title="BM25 weight alpha", y_title="dev nDCG@10",
                                                chosen=chosen["hybrid_alpha"], references=refs), width="stretch")
            st.caption("alpha = 0 is Dense alone, alpha = 1 is BM25 alone.")
        with right:
            st.altair_chart(charts.simple_curve(rrf, "rrf_k", "nDCG@10", color=theme.color("hybrid_rrf"),
                                                x_title="RRF constant k (log scale)", y_title="dev nDCG@10",
                                                chosen=chosen["rrf_k"], references=refs, log_x=True), width="stretch")
            st.caption("Small k lets the top ranks dominate; large k treats all ranks more equally.")
        depth = reports.fusion_depth_frame(tuning)
        st.markdown("**Candidate depth**: best settings at each depth.")
        st.dataframe(depth.style.format({c: "{:.4f}" for c in depth.columns if "@" in c} |
                                        {"Mean latency (ms)": "{:.0f}"}), width="stretch")
        st.caption("Depths 20 and 50 are scored at cutoffs up to 20 only, because they cannot fill a 100-deep "
                   "ranking. Latency is one weighted-fusion query on dev, mostly spent encoding the question.")


def _efficiency(report, output_dir):
    bench = resources.artifact(str(output_dir), "latency_test.json")
    if bench:
        names = [m for m in theme.MODEL_ORDER if m in bench["models"]]
        frame = pd.DataFrame({theme.label(m): {"Mean": bench["models"][m]["mean_ms"],
                                               "Median": bench["models"][m]["median_ms"],
                                               "p95": bench["models"][m]["p95_ms"]} for m in names})
        st.markdown(f"**Query latency** (ms per question, {bench['queries']} test questions x {bench['repeats']} "
                    f"runs after {bench['warmup_queries']} warmup queries, one process, top 100)")
        st.altair_chart(charts.grouped_bars(frame.rename_axis("Statistic"), None, "Milliseconds", fmt=".1f",
                                            height=300), width="stretch")
        one = bench["one_time"]
        ref = bench["models"].get("bm25_rank_bm25")
        theme.kpis([("TF-IDF index", f"{one['tfidf_initialization_seconds']:.1f} s", "build", False, theme.color("tfidf")),
                    ("BM25 index", f"{one['bm25_initialization_seconds']:.1f} s", "build", False, theme.color("bm25")),
                    ("MiniLM load", f"{one['dense_model_load_seconds']:.1f} s", "model files", False, theme.color("dense")),
                    ("Dense ready", f"{one['dense_initialization_seconds']:.1f} s", "load + cached embeddings", False, theme.color("dense")),
                    ("Embedding the corpus", f"{one['dense_corpus_encoding_minutes_original_run']} min",
                     "one time, CPU", False, theme.color("dense"))])
        if ref:
            st.caption(f"The original rank_bm25 code path takes {ref['mean_ms']:.0f} ms per query on the same "
                       f"machine (first {ref['queries']} questions); the inverted index gives identical scores in "
                       f"{bench['models']['bm25']['mean_ms']:.1f} ms. Dense is fast because the passage embeddings "
                       "are precomputed: a query costs one small encoder pass and one matrix product.")
        st.caption(bench["definition"])
    timing = reports.timing_table(report)
    cutoff = reports.default_cutoff(report)
    frame = pd.DataFrame({"Model": timing.index, "Latency": timing["Mean latency (ms)"].values,
                          "Quality": reports.metrics_table(report, cutoff)["nDCG"].reindex(timing.index).values})
    with st.expander("Timings recorded during the benchmark run itself", expanded=not bench):
        st.altair_chart(charts.quality_latency(frame, f"nDCG@{cutoff}"), width="stretch")
        st.dataframe(timing.style.format({c: "{:.2f}" for c in timing.columns if c != "Cached embeddings"}),
                     width="stretch")
        st.caption(report.get("timing_definition", ""))


def _errors(report, output_dir):
    analysis = analysis_for(report, output_dir)
    if not analysis:
        theme.note("Run <code>python -m src.evaluation.presentation_experiments analysis</code> for the error "
                   "analysis of the final test run.", "info")
        return
    fail = analysis["failures"]
    theme.kpis([("questions", f"{analysis['evaluated_queries']}", "test", False),
                ("no model has a relevant passage in its top 10", f"{fail['no_model_top10']}", "", True),
                ("none in any top 100", f"{fail['no_model_top100']}", "", False)])
    order = ["success", "ranking", "candidate"]
    labels = {"success": "relevant in top 10", "ranking": "ranking failure (rank 11 to 100)",
              "candidate": "retrieval failure (not in top 100)"}
    frame = pd.DataFrame({theme.label(m): {labels[k]: v[k] for k in order} for m, v in fail["per_model"].items()}).T
    st.altair_chart(charts.stacked_share(frame, [labels[k] for k in order], OUTCOME_COLORS, "share of test questions"),
                    width="stretch")
    st.caption("Ranking failure: a judged relevant passage was retrieved but placed below rank 10. Retrieval "
               "failure: none reached the top 100. FiQA judgments are incomplete, so some failures may be "
               "useful passages nobody judged.")
    theme.section("Performance by question type", "Mean nDCG@10 per group. Rules are listed below the table.")
    cats = pd.DataFrame(analysis["categories"]).T
    cats.index.name = "Group"
    shown = cats.rename(columns=theme.label)
    st.dataframe(shown.style.format({c: "{:.3f}" for c in shown.columns if c != "queries"} | {"queries": "{:.0f}"}),
                 width="stretch")
    st.caption("; ".join(f"{k}: {v}" for k, v in analysis["category_rules"].items()) + ".")
    theme.section("Notable groups of questions")
    st.dataframe(pd.DataFrame([{"Group": k, "Questions": v["count"],
                                "Shortest example": v["examples"][0]["text"] if v["examples"] else ""}
                               for k, v in analysis["scenarios"].items()]), hide_index=True, width="stretch")
    theme.section("Top-10 agreement between models", "Average overlap of two models' top-10 sets.")
    matrix = resources.overlap(output_dir, 10, resources.stamp(output_dir))
    st.altair_chart(charts.heatmap(matrix, "Mean Jaccard", height=70 * len(matrix) + 50), width="stretch")


def _provenance(report):
    st.markdown("Where every important setting comes from.")
    st.dataframe(pd.DataFrame(provenance.rows()).astype(str), hide_index=True, width="stretch")
    with st.expander("Run configuration and environment"):
        st.json(reports.run_configuration(report), expanded=True)
    with st.expander("Model identity, preprocessing and hyperparameters as recorded in the report"):
        for card in reports.model_cards(report):
            st.markdown(f"**{card['model']}** · {card['status']}")
            st.json({k: v for k, v in card.items() if k not in ("model", "status") and v is not None}, expanded=False)
    st.caption(f"Live settings in config.py: k1 = {DEFAULTS.bm25_k1}, b = {DEFAULTS.bm25_b}, RRF k = {DEFAULTS.rrf_k}, "
               f"alpha = {DEFAULTS.hybrid_alpha}, candidate depth = {DEFAULTS.fusion_candidate_k}.")
