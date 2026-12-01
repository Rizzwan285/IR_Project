"""Altair chart builders with one consistent, recessive style.

Rules followed everywhere: colour follows the model (never its rank), grouped rather than
stacked bars for independent measures, one y-axis per chart, hairline grid, legend on top
for two or more series, tooltips on every mark, and full 0-1 axes for bounded metrics so
differences are not visually exaggerated.
"""
import altair as alt
import pandas as pd
from src.ui.theme import MODEL_COLORS

FONT = '"Source Sans", "Source Sans Pro", sans-serif'
INK, MUTED, GRID, DOMAIN = "#13293D", "#556B7D", "#E7EDF2", "#C9D4DC"


def style(chart, height=320):
    return (chart.properties(height=height, background="transparent")
            .configure(font=FONT)
            .configure_view(strokeWidth=0)
            .configure_axis(gridColor=GRID, domainColor=DOMAIN, tickColor=DOMAIN, labelColor=MUTED,
                            titleColor=INK, labelFontSize=12, titleFontSize=12, titleFontWeight=600,
                            labelPadding=6, titlePadding=10)
            .configure_legend(orient="top", labelColor=INK, labelFontSize=12, titleFontSize=12,
                              symbolType="circle", symbolSize=110, columnPadding=18, title=None)
            .configure_title(color=INK, fontSize=14, fontWeight=600, anchor="start"))


def model_scale(names):
    return alt.Scale(domain=list(names), range=[MODEL_COLORS.get(n, "#8496A5") for n in names])


def grouped_bars(frame, x_title, y_title, *, y_domain=None, fmt=".4f", height=340, colors=True):
    """Wide frame (index = x categories, columns = models) -> grouped bars with explicit order."""
    name = frame.index.name or "Category"
    categories, series = list(frame.index), list(frame.columns)
    long = frame.rename_axis(name).reset_index().melt(id_vars=name, var_name="Model", value_name="Value")
    color = alt.Color("Model:N", sort=series, scale=model_scale(series) if colors else alt.Undefined)
    chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, stroke="white",
                                     strokeWidth=1).encode(
        x=alt.X(f"{name}:N", title=x_title, sort=categories, axis=alt.Axis(labelAngle=0, grid=False)),
        xOffset=alt.XOffset("Model:N", sort=series),
        y=alt.Y("Value:Q", title=y_title, scale=alt.Scale(domain=y_domain) if y_domain else alt.Undefined),
        color=color,
        tooltip=[alt.Tooltip(f"{name}:N"), alt.Tooltip("Model:N"), alt.Tooltip("Value:Q", format=fmt)],
    )
    return style(chart, height)


def ranked_bars(scores, title, *, fmt=".4f", height=None, highlight=None, domain=(0, None)):
    """Horizontal bars, one per model, sorted best first, value labelled at the bar end."""
    frame = pd.DataFrame({"Model": list(scores), "Value": list(scores.values())}).sort_values("Value", ascending=False)
    order = frame["Model"].tolist()
    upper = domain[1] if domain[1] is not None else float(frame["Value"].max()) * 1.18
    base = alt.Chart(frame).encode(
        y=alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelFontSize=13, labelColor=INK, grid=False,
                                                                  ticks=False, domain=False, labelPadding=10)),
        x=alt.X("Value:Q", title=title, scale=alt.Scale(domain=[domain[0], upper])),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("Value:Q", format=fmt)],
    )
    bars = base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=22).encode(
        color=alt.Color("Model:N", scale=model_scale(order), legend=None),
        opacity=(alt.condition(alt.datum.Model == highlight, alt.value(1.0), alt.value(0.55))
                 if highlight else alt.value(1.0)))
    labels = base.mark_text(align="left", dx=6, color=INK, fontSize=12, fontWeight=600).encode(
        text=alt.Text("Value:Q", format=fmt))
    return style(bars + labels, height or 46 * len(frame) + 30)


def cutoff_lines(frame, metric, height=340):
    """Index = cutoff k, columns = models. Ordinal x so the 1..100 cutoffs are evenly spaced."""
    series = list(frame.columns)
    long = frame.rename_axis("k").reset_index().melt(id_vars="k", var_name="Model", value_name="Value")
    long["k"] = long["k"].astype(str)
    order = [str(k) for k in frame.index]
    base = alt.Chart(long).encode(
        x=alt.X("k:O", sort=order, title="Cutoff k", axis=alt.Axis(labelAngle=0, grid=False)),
        y=alt.Y("Value:Q", title=f"{metric}@k", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", sort=series, scale=model_scale(series)),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("k:O", title="k"), alt.Tooltip("Value:Q", format=".4f")])
    return style(base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=70, stroke="white",
                                                                 strokeWidth=1.5), height)


def heatmap(frame, title, *, fmt=".2f", height=330, domain=(0, 1)):
    """Square model x model matrix, one-hue sequential scale, value printed in each cell."""
    names = list(frame.columns)
    long = frame.rename_axis("Row").reset_index().melt(id_vars="Row", var_name="Column", value_name="Value")
    base = alt.Chart(long).encode(
        x=alt.X("Column:N", sort=names, title=None, axis=alt.Axis(labelAngle=0, orient="bottom", ticks=False,
                                                                  domain=False, labelColor=INK, labelOverlap=False,
                                                                  labelExpr="split(datum.label, ' ')")),
        y=alt.Y("Row:N", sort=names, title=None, axis=alt.Axis(ticks=False, domain=False, labelColor=INK)))
    cells = base.mark_rect(cornerRadius=4, stroke="white", strokeWidth=2).encode(
        color=alt.Color("Value:Q", title=None, scale=alt.Scale(domain=list(domain), range=["#EEF5FB", "#1757ac"]),
                        legend=alt.Legend(orient="right", gradientLength=180, format=fmt)),
        tooltip=[alt.Tooltip("Row:N", title="Model"), alt.Tooltip("Column:N", title="vs"),
                 alt.Tooltip("Value:Q", title=title, format=fmt)])
    text = base.mark_text(fontSize=13, fontWeight=600).encode(
        text=alt.Text("Value:Q", format=fmt),
        color=alt.condition(alt.datum.Value > (domain[0] + domain[1]) / 2, alt.value("#FFFFFF"), alt.value(INK)))
    return style(cells + text, height)


def quality_latency(frame, metric, height=360):
    """frame columns: Model, Latency, Quality. Log x (latencies span two orders of magnitude)."""
    names = frame["Model"].tolist()
    base = alt.Chart(frame).encode(
        x=alt.X("Latency:Q", title="Mean end-to-end query latency (ms, log scale)",
                scale=alt.Scale(type="log", nice=False, padding=30)),
        y=alt.Y("Quality:Q", title=metric, scale=alt.Scale(domain=[0, max(0.5, frame["Quality"].max() * 1.15)])),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("Latency:Q", title="Mean latency (ms)", format=".1f"),
                 alt.Tooltip("Quality:Q", title=metric, format=".4f")])
    points = base.mark_point(filled=True, size=220, stroke="white", strokeWidth=2).encode(
        color=alt.Color("Model:N", sort=names, scale=model_scale(names)))
    split = float(frame["Latency"].median()) if len(frame) > 2 else float(frame["Latency"].max()) + 1
    right = base.transform_filter(alt.datum.Latency > split).mark_text(
        align="right", dx=-16, fontSize=12, fontWeight=600, color=INK).encode(text="Model:N")
    left = base.transform_filter(alt.datum.Latency <= split).mark_text(
        align="left", dx=16, fontSize=12, fontWeight=600, color=INK).encode(text="Model:N")
    return style(points + right + left, height)


def tuning_curve(frame, x, x_title, metric, references, chosen, height=320, log_x=False):
    """Dev-split sweep: metric vs parameter, horizontal rules for the component baselines."""
    bounds = [float(frame[x].min()), float(frame[x].max())]
    scale = alt.Scale(type="log", domain=bounds, nice=False) if log_x else alt.Scale(domain=bounds)
    line = alt.Chart(frame).mark_line(strokeWidth=2, color="#e24d8b", point=alt.OverlayMarkDef(
        filled=True, size=55, color="#e24d8b")).encode(
        x=alt.X(f"{x}:Q", title=x_title, scale=scale),
        y=alt.Y(f"{metric}:Q", title=f"Dev {metric}", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip(f"{x}:Q", title=x_title), alt.Tooltip(f"{metric}:Q", format=".4f")])
    ref = pd.DataFrame([{"Reference": name, "Value": value} for name, value in references.items()])
    rules = alt.Chart(ref).mark_rule(strokeWidth=1.5).encode(
        y="Value:Q", color=alt.Color("Reference:N", scale=model_scale(list(references)), title=None),
        tooltip=[alt.Tooltip("Reference:N"), alt.Tooltip("Value:Q", format=".4f")])
    pick = frame[frame[x] == chosen]
    star = alt.Chart(pick).mark_point(shape="diamond", size=260, filled=True, color="#13293D",
                                      stroke="white", strokeWidth=2).encode(
        x=f"{x}:Q", y=f"{metric}:Q",
        tooltip=[alt.Tooltip(f"{x}:Q", title=f"Chosen {x_title}"), alt.Tooltip(f"{metric}:Q", format=".4f")])
    y_pick = float(pick[metric].iloc[0]) if len(pick) else 0.0
    nearest = min(references.values(), key=lambda v: abs(v - y_pick)) if references else y_pick - 1
    label = alt.Chart(pick).mark_text(dy=22 if nearest > y_pick else -18, fontWeight=700, color="#13293D", fontSize=12).encode(
        x=f"{x}:Q", y=f"{metric}:Q", text=alt.value("chosen on dev"))
    return style(rules + line + star + label, height)


def win_tie_loss(frame, height=None):
    """Diverging horizontal bars: A wins to the right, B wins to the left, ties grey in the middle."""
    first, tie, second = "First model better", "Tie (equal score)", "Second model better"
    rows = []
    for _, r in frame.iterrows():
        total = r["A wins"] + r["Ties"] + r["B wins"]
        half = r["Ties"] / 2
        rows += [{"Comparison": r["Comparison"], "Outcome": first, "Who": f"{r['A']} better", "Start": half,
                  "End": half + r["A wins"], "Count": r["A wins"], "Share": r["A wins"] / total},
                 {"Comparison": r["Comparison"], "Outcome": tie, "Who": "Tie", "Start": -half, "End": half,
                  "Count": r["Ties"], "Share": r["Ties"] / total},
                 {"Comparison": r["Comparison"], "Outcome": second, "Who": f"{r['B']} better",
                  "Start": -half - r["B wins"], "End": -half, "Count": r["B wins"], "Share": r["B wins"] / total}]
    long = pd.DataFrame(rows)
    order = frame["Comparison"].tolist()
    chart = alt.Chart(long).mark_bar(height=18, stroke="white", strokeWidth=1).encode(
        y=alt.Y("Comparison:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelColor=INK, ticks=False)),
        x=alt.X("Start:Q", title="← second model better   ·   number of questions   ·   first model better →"),
        x2="End:Q",
        color=alt.Color("Outcome:N", sort=[second, tie, first],
                        scale=alt.Scale(domain=[second, tie, first], range=["#ec4647", "#C9D4DC", "#1757ac"])),
        tooltip=[alt.Tooltip("Comparison:N"), alt.Tooltip("Who:N", title="Outcome"),
                 alt.Tooltip("Count:Q", title="Questions"), alt.Tooltip("Share:Q", format=".1%")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=DOMAIN).encode(x="x:Q")
    return style(chart + zero, height or 34 * len(order) + 50)


# ----------------------------------------------------------------------------- experiment charts
def param_heatmap(frame, x, y, value, *, chosen=None, original=None, height=300, fmt=".4f"):
    """Grid search result: one cell per (x, y) pair with its value printed; chosen cell outlined."""
    xs, ys = sorted(frame[x].unique()), sorted(frame[y].unique())
    data = frame.assign(**{f"{x}_s": frame[x].map(str), f"{y}_s": frame[y].map(str)})
    low, high = float(frame[value].min()), float(frame[value].max())
    base = alt.Chart(data).encode(
        x=alt.X(f"{x}_s:O", sort=[str(v) for v in xs], title=x, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}_s:O", sort=[str(v) for v in reversed(ys)], title=y))
    cells = base.mark_rect(stroke="white", strokeWidth=1.5).encode(
        color=alt.Color(f"{value}:Q", scale=alt.Scale(domain=[low, high], range=["#F2F5F8", "#1F5F8B"]),
                        legend=alt.Legend(title=f"dev {value}", orient="right", format=".3f", gradientLength=160)),
        tooltip=[alt.Tooltip(f"{x}:Q"), alt.Tooltip(f"{y}:Q"), alt.Tooltip(f"{value}:Q", format=fmt)])
    text = base.mark_text(fontSize=12).encode(
        text=alt.Text(f"{value}:Q", format=".3f"),
        color=alt.condition(alt.datum[value] > (low + high) / 2, alt.value("#FFFFFF"), alt.value(INK)))
    layers = [cells, text]
    for point, colour, dash in ((original, "#5B6872", [4, 3]), (chosen, "#C0392B", [])):
        if point is not None:
            pick = data[(data[x] == point[0]) & (data[y] == point[1])]
            layers.append(alt.Chart(pick).mark_rect(fill=None, stroke=colour, strokeWidth=3, strokeDash=dash).encode(
                x=alt.X(f"{x}_s:O", sort=[str(v) for v in xs]), y=alt.Y(f"{y}_s:O", sort=[str(v) for v in reversed(ys)])))
    return style(alt.layer(*layers), height)


def grouped_config_bars(frame, value_columns, colors, y_title, *, height=320, y_domain=None):
    """Wide frame (index = configuration) -> grouped bars, one colour per value column."""
    name = frame.index.name or "Configuration"
    long = frame[value_columns].rename_axis(name).reset_index().melt(id_vars=name, var_name="Series",
                                                                     value_name="Value")
    chart = alt.Chart(long).mark_bar().encode(
        x=alt.X(f"{name}:N", sort=list(frame.index), title=None, axis=alt.Axis(labelAngle=0, labelLimit=160,
                                                                               labelExpr="split(datum.label, '+')")),
        xOffset=alt.XOffset("Series:N", sort=value_columns),
        y=alt.Y("Value:Q", title=y_title, scale=alt.Scale(domain=y_domain) if y_domain else alt.Undefined),
        color=alt.Color("Series:N", sort=value_columns, scale=alt.Scale(domain=value_columns, range=colors)),
        tooltip=[alt.Tooltip(f"{name}:N"), alt.Tooltip("Series:N"), alt.Tooltip("Value:Q", format=".4f")])
    return style(chart, height)


def interval_chart(rows, metric, height=None):
    """rows: [{Model, mean, low, high}] as points with 95% interval whiskers, best at the top."""
    frame = pd.DataFrame(rows).sort_values("mean", ascending=False)
    order = frame["Model"].tolist()
    base = alt.Chart(frame).encode(y=alt.Y("Model:N", sort=order, title=None,
                                           axis=alt.Axis(labelColor=INK, labelFontSize=13, ticks=False, domain=False)))
    rule = base.mark_rule(strokeWidth=2.5).encode(
        x=alt.X("low:Q", title=f"{metric} with 95% bootstrap interval", scale=alt.Scale(zero=False)), x2="high:Q",
        color=alt.Color("Model:N", scale=model_scale(order), legend=None))
    point = base.mark_point(filled=True, size=120, color=INK).encode(
        x="mean:Q", tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("mean:Q", format=".4f"),
                             alt.Tooltip("low:Q", format=".4f"), alt.Tooltip("high:Q", format=".4f")])
    label = base.mark_text(align="left", dx=10, dy=-10, fontSize=11, color=MUTED).encode(
        x="high:Q", text=alt.Text("mean:Q", format=".3f"))
    return style(rule + point + label, height or 44 * len(frame) + 40)


def stacked_share(frame, order, colors, x_title, height=None):
    """frame: rows = models, columns = outcome categories (counts). Horizontal 100% stacked bars."""
    long = frame.rename_axis("Model").reset_index().melt(id_vars="Model", var_name="Outcome", value_name="Count")
    chart = alt.Chart(long).mark_bar(height=22).encode(
        y=alt.Y("Model:N", sort=list(frame.index), title=None, axis=alt.Axis(labelColor=INK, ticks=False)),
        x=alt.X("Count:Q", stack="normalize", title=x_title, axis=alt.Axis(format="%")),
        color=alt.Color("Outcome:N", sort=order, scale=alt.Scale(domain=order, range=colors)),
        order=alt.Order("rank:Q"),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("Outcome:N"), alt.Tooltip("Count:Q")]).transform_calculate(
        rank=" + ".join(f"(datum.Outcome == '{o}') * {i}" for i, o in enumerate(order)))
    return style(chart, height or 36 * len(frame) + 60)


def line_chart(frame, x, y, series, *, colors=None, x_title=None, y_title=None, height=280, log_x=False,
               y_domain=None, dash=None):
    """Long frame -> one line per series. Used for the illustrative BM25 and normalization curves."""
    scale = alt.Scale(type="log") if log_x else alt.Undefined
    names = list(dict.fromkeys(frame[series]))
    chart = alt.Chart(frame).mark_line(strokeWidth=2.5).encode(
        x=alt.X(f"{x}:Q", title=x_title or x, scale=scale),
        y=alt.Y(f"{y}:Q", title=y_title or y, scale=alt.Scale(domain=y_domain) if y_domain else alt.Undefined),
        color=alt.Color(f"{series}:N", sort=names,
                        scale=alt.Scale(domain=names, range=colors) if colors else alt.Undefined),
        strokeDash=alt.StrokeDash(f"{series}:N", legend=None) if dash else alt.Undefined,
        tooltip=[alt.Tooltip(f"{series}:N"), alt.Tooltip(f"{x}:Q", format=".2f"), alt.Tooltip(f"{y}:Q", format=".3f")])
    return style(chart, height)


def simple_curve(frame, x, y, *, color="#1F5F8B", x_title=None, y_title=None, chosen=None, references=None,
                 height=280, log_x=False):
    """One tuning curve with optional reference lines (dict name -> (value, colour)) and a chosen marker."""
    bounds = [float(frame[x].min()), float(frame[x].max())]
    scale = alt.Scale(type="log", domain=bounds, nice=False) if log_x else alt.Scale(domain=bounds)
    line = alt.Chart(frame).mark_line(strokeWidth=2, color=color, point=alt.OverlayMarkDef(filled=True, size=45,
                                                                                         color=color)).encode(
        x=alt.X(f"{x}:Q", title=x_title or x, scale=scale),
        y=alt.Y(f"{y}:Q", title=y_title or y, scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip(f"{x}:Q"), alt.Tooltip(f"{y}:Q", format=".4f")])
    layers = [line]
    if references:
        ref = pd.DataFrame([{"Reference": k, "Value": v[0]} for k, v in references.items()])
        layers.insert(0, alt.Chart(ref).mark_rule(strokeWidth=1.5, strokeDash=[5, 3]).encode(
            y="Value:Q", color=alt.Color("Reference:N", title=None, scale=alt.Scale(
                domain=list(references), range=[v[1] for v in references.values()])),
            tooltip=[alt.Tooltip("Reference:N"), alt.Tooltip("Value:Q", format=".4f")]))
    if chosen is not None:
        pick = frame[frame[x] == chosen]
        layers.append(alt.Chart(pick).mark_point(shape="diamond", size=220, filled=True, color="#C0392B").encode(
            x=f"{x}:Q", y=f"{y}:Q", tooltip=[alt.Tooltip(f"{x}:Q", title="selected"), alt.Tooltip(f"{y}:Q", format=".4f")]))
    return style(alt.layer(*layers), height)
