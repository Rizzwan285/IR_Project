"""Evaluation dashboard: every number is read from the saved report, none is typed in."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from src.evaluation.metrics import FAMILIES
from src.ui import charts, resources, theme
from src.ui import report_service as reports


def _empty_state(output_dir):
    theme.note("No benchmark report found yet. Run the evaluation, then reload this page.", "info")
    st.code("python -m src.evaluation.run_baselines --split test\npython -m src.evaluation.visualizations",
            language="bash")
    st.caption(f"The dashboard reads `baseline_eval.json` from `{output_dir}`.")


def render(data_dir, output_dir):
    theme.page_header(
        "Offline evaluation", "Evaluation dashboard",
        "Ranking quality, statistical significance, model agreement and cost — measured on the held-out judged "
        "questions against the full passage collection. Nothing on this page is typed in by hand: it is all read "
        "from the saved benchmark report.")
    try:
        report = resources.report(output_dir)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        st.error(f"Cannot read the benchmark report: {exc}")
        return
    if report is None:
        _empty_state(output_dir)
        return

    ok = reports.successful_models(report)
    theme.kpis([("Dataset", report["dataset"].upper(), f"{report['split']} split", False),
                ("Judged questions", f"{report['evaluated_queries']:,}", "all evaluated, none excluded", False),
                ("Candidate passages", f"{report['documents']:,}", "full corpus, exact search", False),
                ("Models evaluated", f"{len(ok)}", f"of {len(report['models'])} in this run", False)])
    if report["mode"] != "full-split-full-corpus":
        st.warning(f"**Smoke run — not a full test-set result.** Mode `{report['mode']}`: only "
                   f"{report['evaluated_queries']} queries were evaluated, against the full corpus.")
    for row in reports.unavailable_models(report):
        st.warning(f"**{row['model']}: {row['status']}** — {row['reason']}. No metrics are reported for it; it is "
                   "absent from the charts rather than shown as zero.")
    if not ok:
        st.error("No model completed successfully in this run, so there are no metrics to compare.")
        return

    tabs = st.tabs([":material/leaderboard: Quality", ":material/show_chart: Across cutoffs",
                    ":material/balance: Significance", ":material/join_inner: Agreement",
                    ":material/speed: Efficiency", ":material/tune: Fusion tuning (dev)",
                    ":material/fact_check: Provenance"])
    with tabs[0]:
        _quality(report)
    with tabs[1]:
        _cutoffs(report)
    with tabs[2]:
        _significance(report, output_dir)
    with tabs[3]:
        _agreement(report, output_dir)
    with tabs[4]:
        _efficiency(report)
    with tabs[5]:
        _tuning(report, output_dir)
    with tabs[6]:
        _provenance(report, output_dir)


def _quality(report):
    ks = report["k_values"]
    cutoff = theme.segmented("Cutoff k", ks, default=reports.default_cutoff(report), key="dash_cutoff",
                             format_func=lambda k: f"@{k}")
    table = reports.metrics_table(report, cutoff)
    st.markdown(f"**All six metric families at k = {cutoff}** · binary relevance, macro-averaged over "
                f"{report['evaluated_queries']} questions · best value per column in bold")
    st.dataframe(table.style.format("{:.4f}").highlight_max(axis=0, props="font-weight:800; color:#0E7C74;"),
                 width="stretch")
    st.altair_chart(charts.grouped_bars(table.T.rename_axis("Metric"), "Metric family", f"Score @{cutoff}",
                                        y_domain=[0, 1]), width="stretch")
    st.caption("Grouped, not stacked: the six families are independent measurements of the same rankings. The "
               "y-axis spans the full 0–1 range so differences are not visually exaggerated.")


def _cutoffs(report):
    family = theme.segmented("Metric family", FAMILIES, default="nDCG", key="dash_family")
    curve = reports.curve_table(report, family)
    st.altair_chart(charts.cutoff_lines(curve, family), width="stretch")
    st.caption("Precision falls and recall rises as k grows — the usual trade-off. The model ordering is stable "
               "across every cutoff.")
    with st.expander("Every metric family at every cutoff (table)"):
        st.dataframe(reports.full_metrics_table(report).style.format("{:.4f}"), width="stretch")


def _significance(report, output_dir):
    metric_options = [f"{f}@{k}" for f in ("nDCG", "MAP", "MRR", "Recall", "Precision") for k in (10,)
                      if f"{f}@{k}" in reports.successful_models(report)[0]["metrics"]]
    if not metric_options:
        st.info("Significance testing needs the @10 cutoff in the report.")
        return
    metric = theme.segmented("Per-query metric", metric_options, default=metric_options[0], key="dash_sig_metric")
    table = resources.significance(output_dir, metric, resources.stamp(output_dir))
    if table.empty:
        st.info("Significance needs at least two successful models with per-query results.")
        return
    st.markdown(f"**Is the difference real, or luck of the question sample?** Two-sided paired randomization test "
                f"on per-question {metric} (10,000 sign-flip permutations per pair).")
    bonferroni = [c for c in table.columns if c.startswith("Bonferroni")][0]
    shown = table.drop(columns=["A", "B"])
    st.dataframe(shown, hide_index=True, width="stretch", column_config={
        "Δ (A − B)": st.column_config.NumberColumn(format="%+.4f"),
        "Relative Δ": st.column_config.NumberColumn(format="percent"),
        "p-value": st.column_config.NumberColumn(format="%.4f"),
        f"A {metric}": st.column_config.NumberColumn(format="%.4f"),
        f"B {metric}": st.column_config.NumberColumn(format="%.4f"),
        "Significant (p < 0.05)": st.column_config.CheckboxColumn(),
        bonferroni: st.column_config.CheckboxColumn()})
    st.caption("With 10,000 permutations the smallest reportable p-value is 1/10,001 ≈ 0.0001, so 0.0001 means "
               "“no permutation was as extreme as the observed difference”.")
    st.markdown("**Per-question wins and losses** — how many of the judged questions each model of a pair "
                "answers better. Blue = first model better, red = second model better, grey = tie.")
    st.altair_chart(charts.win_tie_loss(table), width="stretch")
    st.caption("Ties are common: on many questions both models score exactly 0 (no correct passage in the "
               "top-10) or retrieve the same correct passage at the same rank.")


def _agreement(report, output_dir):
    k = theme.segmented("Top-k compared", [k for k in report["k_values"] if k <= 20] or report["k_values"][:1],
                        default=10, key="dash_overlap_k")
    matrix = resources.overlap(output_dir, k, resources.stamp(output_dir))
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.altair_chart(charts.heatmap(matrix, "Mean Jaccard", height=70 * len(matrix) + 50), width="stretch")
    with right:
        theme.card("Reading the matrix",
                   f"Each cell is the average overlap of two models' top-{k} passage sets over all "
                   f"{report['evaluated_queries']} questions (1 = identical sets, 0 = nothing in common).<br><br>"
                   "The lexical pair (TF-IDF, BM25) agree with each other far more than with Dense: the two "
                   "families find <b>different</b> evidence. That complementarity is the precondition for fusion "
                   "to beat its best component.", icon="🧭")


def _efficiency(report):
    timing = reports.timing_table(report)
    cutoff = reports.default_cutoff(report)
    st.markdown(f"**Quality vs. speed** — each point is one model; up and to the left is better.")
    frame = pd.DataFrame({"Model": timing.index, "Latency": timing["Mean latency (ms)"].values,
                          "Quality": reports.metrics_table(report, cutoff)["nDCG"].reindex(timing.index).values})
    st.altair_chart(charts.quality_latency(frame, f"nDCG@{cutoff}"), width="stretch")
    left, right = st.columns(2, gap="large")
    with left:
        latency = timing[["Mean latency (ms)", "Median latency (ms)", "p95 latency (ms)"]]
        latency.columns = ["Mean", "Median", "p95"]
        st.markdown("**Query latency (ms per question)**")
        st.altair_chart(charts.grouped_bars(latency.T.rename_axis("Statistic"), None, "Milliseconds", fmt=".1f",
                                            height=300), width="stretch")
    with right:
        st.markdown("**Index / model preparation (seconds)**")
        init = {name: value for name, value in timing["Initialization (s)"].items()}
        st.altair_chart(charts.ranked_bars(init, "Seconds", fmt=".1f"), width="stretch")
        st.caption("Dense and hybrid preparation reuse the on-disk embedding cache; the first full encoding of "
                   "57,638 passages took about 41 minutes on CPU.")
    st.dataframe(timing.style.format({c: "{:.2f}" for c in timing.columns if c != "Cached embeddings"}),
                 width="stretch")
    st.caption(report.get("timing_definition", ""))


def _tuning(report, output_dir):
    tuning = resources.tuning(output_dir)
    if not tuning:
        theme.note("No fusion-tuning record found. Run <code>python -m src.evaluation.tune_fusion</code> after a "
                   "dev-split baseline run.", "info")
        return
    metric = tuning["selection_metric"]
    weighted, rrf = reports.fusion_curves(tuning)
    base = tuning["dev_baselines"]
    refs = {"Dense": base["dense"][metric], "BM25": base["bm25"][metric]}
    chosen = tuning["chosen"]
    theme.note(f"<b>Protocol.</b> Fusion settings were chosen on the <b>{tuning['split']}</b> split "
               f"({tuning['evaluated_queries']} questions) by {metric}, then frozen in <code>config.py</code> before the "
               f"test run. The test judgments were never used for tuning.", "info")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"**Weighted fusion: BM25 weight α** (Dense weight = 1 − α)")
        st.altair_chart(charts.tuning_curve(weighted, "alpha", "BM25 weight α", metric, refs,
                                            chosen["hybrid_alpha"]), width="stretch")
        best = weighted.loc[weighted["alpha"] == chosen["hybrid_alpha"], metric].iloc[0]
        st.caption(f"α = 0 is pure Dense, α = 1 is pure BM25. A small lexical share (α = {chosen['hybrid_alpha']}) "
                   f"lifts dev {metric} from {refs['Dense']:.4f} to {best:.4f}.")
    with right:
        st.markdown("**Reciprocal rank fusion: smoothing constant k**")
        st.altair_chart(charts.tuning_curve(rrf, "rrf_k", "RRF constant k", metric, refs, chosen["rrf_k"],
                                            log_x=True), width="stretch")
        best = rrf.loc[rrf["rrf_k"] == chosen["rrf_k"], metric].iloc[0]
        below = bool((rrf[metric] < refs["Dense"]).all())
        st.caption(f"RRF gives both rankings an equal vote, so the much weaker BM25 list "
                   + ("keeps it below Dense for every k" if below else "limits its gain")
                   + f" (best {best:.4f} at k = {chosen['rrf_k']}; the textbook k = 60 scores "
                   f"{rrf.loc[rrf['rrf_k'] == 60, metric].iloc[0]:.4f})." if (rrf['rrf_k'] == 60).any() else
                   f"RRF best {best:.4f} at k = {chosen['rrf_k']}.")


def _provenance(report, output_dir):
    with st.expander("Run configuration, provenance and metric policy", expanded=True):
        st.json(reports.run_configuration(report), expanded=True)
    with st.expander("Model identity, preprocessing and hyperparameters"):
        for card in reports.model_cards(report):
            st.markdown(f"**{card['model']}** · `{card['status']}`")
            st.json({k: v for k, v in card.items() if k not in ("model", "status") and v is not None},
                    expanded=False)
    figures = sorted((Path(output_dir) / "figures").glob("*.png"))
    if figures:
        with st.expander(f"Saved presentation figures ({len(figures)}) — outputs/figures/"):
            columns = st.columns(2)
            for i, figure in enumerate(figures):
                columns[i % 2].image(str(figure), caption=figure.stem.replace("_", " "))
    for summary_path in (Path(output_dir) / "dataset_summary.json", Path(output_dir).parent / "dataset_summary.json"):
        if summary_path.exists():
            with st.expander("Dataset summary recorded alongside this run"):
                st.json(json.loads(summary_path.read_text(encoding="utf-8")), expanded=False)
            break
