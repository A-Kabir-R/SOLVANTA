"""All figures. Every function takes finished numbers and returns a chart, so screen, PNG, SVG and the study download show the same figure.

Colours: films and other named things have fixed hues; ordered values (scenarios) use one hue from light to dark together with line styles;
SCAPS results are always open diamonds; recommended candidates are marked in yellow. Checked for colour-vision deficiency on the page background."""
from functools import cache
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd

from .formatting import number
from .parameters import BY_KEY, OUTPUT_BY_KEY

INK, MUTED, GROUND, GRID, GREY = "#12233D", "#47566B", "#FBF9F3", "#ECE7DB", "#B9B3A3"
TEAL, ORANGE, BLUE, SUN = "#1B9E87", "#C7701A", "#3B5FA6", "#E3A32B"
FILM_COLORS = {"C-103": TEAL, "C-104": ORANGE, "C-105": BLUE}
RAMPS = {1: ["#0B6E60"], 2: ["#3FA794", "#07423D"], 3: ["#5FB9A6", "#1B8F7B", "#0A5A50"], 4: ["#63BBA8", "#2C9784", "#0B6E60", "#07423D"], 5: ["#68BEAC", "#3FA794", "#178672", "#0B6257", "#073F3A"]}
CONDITIONS = ["#C7801A", "#1B8F7B", "#123D5A"]        # low, medium and high value of a second input, the order of the colours in the SHAP figures
COLUMNS = alt.ExprRef("width < 480 ? 1 : 3")         # of a legend with long names: one below the other on a phone
DASHES = [[1, 0], [7, 3], [2, 2], [9, 3, 2, 3], [1, 4]]
HEAT = ["#F3F0E7", "#BFE0D7", "#7CC4B3", "#3FA794", "#0B6E60", "#07423D"]
DIVERGING = ["#A3530B", "#DDA36B", "#EDE9DF", "#7CC4B3", "#0B6E60"]
FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"


def finish(chart, height=None):
    if height:
        chart = chart.properties(height=height)
    return (chart.configure(font="Source Sans, sans-serif", background=GROUND).configure_view(stroke=None)
            .configure_legend(labelFontSize=13, titleFontSize=13, labelColor=INK, titleColor=MUTED, titleFontWeight="normal", labelLimit=360)
            .configure_axis(gridColor=GRID, domainColor=GREY, tickColor=GREY, labelColor=MUTED, titleColor=INK, labelFontSize=13, titleFontSize=13, titleFontWeight="normal", labelLimit=400)
            .configure_title(fontSize=14, color=INK, anchor="start", fontWeight="bold"))


def output_title(key):
    o = OUTPUT_BY_KEY[key]
    return f"{o.symbol} ({o.unit})"


def input_title(key, unit):
    return BY_KEY[key].name + ("" if unit in ("fraction", "ratio") else f" ({unit})")


def ticks(low, high, log):
    """Round tick values. On a logarithmic axis: powers of ten, with 2 and 5 between them if there are few."""
    if not log:
        return None
    a, b = np.floor(np.log10(low)), np.ceil(np.log10(high))
    for steps in ((1,), (1, 3), (1, 2, 5), (1, 1.5, 2, 3, 4, 5, 7)):
        values = [float(f"{s * 10 ** e:.6g}") for e in np.arange(a, b + 1) for s in steps]
        values = [v for v in values if low * (1 - 1e-9) <= v <= high * (1 + 1e-9)]
        if len(values) >= 3:
            break
    return values


def input_axis(key, unit, low, high, title=True, channel=alt.X, field="x:Q"):
    log = BY_KEY[key].log
    values = ticks(low, high, log)
    # the label is found by comparison, because Vega and Python write the same number differently (1e+6 and 1e+06)
    extra = {} if values is None else {"values": values, "labelExpr": " : ".join(f"abs(datum.value / {v!r} - 1) < 1e-6 ? '{number(v)}'" for v in values) + " : ''"}
    if values is None:
        extra["tickCount"] = 6
    return channel(field, title=input_title(key, unit) if title else None, scale=alt.Scale(type="log" if log else "linear", domain=[low, high], nice=False), axis=alt.Axis(**extra))


def output_axis(key, title=None, field="Value:Q", zero=False, domain=None):
    return alt.Y(field, title=title or output_title(key), scale=alt.Scale(zero=zero, **({"domain": domain} if domain else {})), axis=alt.Axis(tickCount=6))


def curves(lines, output, key, unit, *, band=None, single=None, scaps=None, marks=None, beyond=None, levels=None, colors=None, level_title=None, height=300, domain=None):
    """Response curves. lines: x, Value, Series and, with several scenarios, Level. band: x, Low, High. single: x, Value, Configuration (ICE).
    scaps: x, Value, Series. marks: x, Value, Name. beyond: x values (from, to) outside the trained range. x in the unit of the axis."""
    low, high = lines.x.min(), lines.x.max()
    x, y = input_axis(key, unit, low, high), output_axis(output, domain=domain)
    layers = []
    if beyond:
        layers.append(alt.Chart(pd.DataFrame({"a": [beyond[0]], "b": [beyond[1]]})).mark_rect(color="#F3E3C8", opacity=0.6).encode(x=alt.X("a:Q"), x2="b:Q"))
    if band is not None:
        layers.append(alt.Chart(band).mark_area(opacity=0.16, color=TEAL).encode(x=x, y=alt.Y("Low:Q", title=output_title(output)), y2="High:Q"))
    if single is not None:
        layers.append(alt.Chart(single).mark_line(strokeWidth=1, opacity=0.45, color=GREY if len(lines) else TEAL).encode(x=x, y=y, detail="Configuration:N",
                      tooltip=[alt.Tooltip("Configuration:N"), alt.Tooltip("x:Q", title=input_title(key, unit), format=".4~g"), alt.Tooltip("Value:Q", title=output_title(output), format=".3f")]))
    names, columns = list(dict.fromkeys(lines.Series)), COLUMNS if levels and colors else 3
    colored_levels = levels and len(names) < 2
    encoding = {"x": x, "y": y}
    if len(names) > 1:
        encoding["color"] = alt.Color("Series:N", scale=alt.Scale(domain=names, range=[(colors or {}).get(n, c) for n, c in zip(names, (TEAL, ORANGE, BLUE))]), legend=alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeWidth=3))
    elif colored_levels:
        encoding["color"] = alt.Color("Level:N", sort=levels, scale=alt.Scale(domain=levels, range=[(colors or {}).get(n, c) for n, c in zip(levels, RAMPS[len(levels)])]), legend=alt.Legend(title=level_title, orient="top", symbolType="stroke", symbolStrokeWidth=3, columns=columns))
    else:
        encoding["color"] = alt.value("#0B6E60")
    if levels:
        encoding["strokeDash"] = alt.StrokeDash("Level:N", sort=levels, scale=alt.Scale(domain=levels, range=DASHES[:len(levels)]),
                                                legend=alt.Legend(title=level_title, orient="top", symbolType="stroke", symbolStrokeWidth=2, symbolStrokeColor=INK, columns=columns))
    if len(lines):
        base = alt.Chart(lines)
        tip = [alt.Tooltip("x:Q", title=input_title(key, unit), format=".4~g"), alt.Tooltip("Value:Q", title=output_title(output), format=".3f")]
        tip += [alt.Tooltip("Series:N", title="Curve")] if len(names) > 1 else []
        tip += [alt.Tooltip("Level:N", title=level_title)] if levels else []
        layers.append(base.mark_line(strokeWidth=2.2).encode(**encoding))
        layers.append(base.mark_point(size=90, opacity=0, filled=True).encode(x=x, y=y, tooltip=tip))
    if marks is not None and len(marks):
        layers.append(alt.Chart(marks).mark_point(size=110, filled=True, shape="circle", color=SUN, stroke=INK, strokeWidth=1.3, opacity=1).encode(
            x=x, y=y, tooltip=[alt.Tooltip("Name:N", title="Point"), alt.Tooltip("x:Q", title=input_title(key, unit), format=".4~g"), alt.Tooltip("Value:Q", title=output_title(output), format=".3f")]))
    if scaps is not None and len(scaps):
        shade = encoding["color"] if len(names) > 1 else alt.value(INK)
        layers.append(alt.Chart(scaps).mark_point(size=85, shape="diamond", filled=False, strokeWidth=2).encode(
            x=x, y=y, color=shade, tooltip=[alt.Tooltip("Simulation_ID:N", title="SCAPS result"), alt.Tooltip("x:Q", title=input_title(key, unit), format=".4~g"), alt.Tooltip("Value:Q", title=output_title(output), format=".3f")]))
    return finish(alt.layer(*layers), height)


def scatter(run, x, y, named, main, cloud=2_000, picked=None, height=400):
    """Candidates, Pareto set and recommended candidates. named: {row: title}; main: the row of the best balance."""
    o, eligible = run.optimum, run.eligible.nonzero()[0]
    main_name = "Best balance" if o.balanced is not None else "Best candidate"
    layers = [("Candidates", list(eligible[:cloud]), GREY, 14), ("Pareto-optimal", [r for r in o.pareto if r not in named], TEAL, 60),
              ("Recommended", [r for r in named if r != main], INK, 110), (main_name, [main], SUN, 180)]
    color = alt.Color("Kind:N", scale=alt.Scale(domain=[q[0] for q in layers], range=[q[2] for q in layers]),
                      legend=alt.Legend(title=None, orient="top", columns=alt.ExprRef("width < 420 ? 2 : 4"), symbolOpacity=1, symbolStrokeWidth=0))
    marks = []
    for kind, rows, _, size in layers:
        points = run.outputs.iloc[rows][[x, y]].assign(Kind=kind, Name=[named.get(r, f"Candidate {r + 1:,}") for r in rows], Row=[int(r) for r in rows])
        front = kind != "Candidates"
        layer = (alt.Chart(points).mark_circle(size=size, opacity=1 if front else 0.45, stroke=INK if kind == main_name else GROUND, strokeWidth=1.5 if front else 0)
                 .encode(x=alt.X(x, type="quantitative", title=output_title(x), scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=6)),
                         y=alt.Y(y, type="quantitative", title=output_title(y), scale=alt.Scale(zero=False)), color=color,
                         tooltip=[alt.Tooltip("Name:N", title="Configuration"), alt.Tooltip(x, type="quantitative", title=output_title(x), format=".3f"), alt.Tooltip(y, type="quantitative", title=output_title(y), format=".3f")]))
        marks.append(layer.add_params(alt.selection_point("pick", fields=["Row"], on="click", empty=False)) if kind == "Pareto-optimal" and picked is not None else layer)
    if picked is not None and picked >= 0:
        marks.append(alt.Chart(run.outputs.iloc[[picked]][[x, y]]).mark_point(size=420, shape="circle", stroke=ORANGE, strokeWidth=2.5, filled=False, opacity=1).encode(x=alt.X(x, type="quantitative"), y=alt.Y(y, type="quantitative")))
    return finish(alt.layer(*marks), height)


def histogram(values, output, marks=(), height=230, title="Share of candidates (%)", zero=True):
    """marks: [(name, value)] drawn as lines. zero: the horizontal axis may include zero."""
    counts, edges = np.histogram(values, bins=min(50, max(10, int(np.sqrt(len(values))))))
    t = pd.DataFrame({"From": edges[:-1], "To": edges[1:], "Share": 100 * counts / max(1, counts.sum())})
    bars = alt.Chart(t).mark_bar(color=TEAL, opacity=0.85, stroke=GROUND, strokeWidth=1).encode(
        x=alt.X("From:Q", title=output_title(output), axis=alt.Axis(tickCount=7), scale=alt.Scale() if zero else alt.Scale(zero=False, nice=False, padding=12)), x2="To:Q", y=alt.Y("Share:Q", title=title, axis=alt.Axis(tickCount=4), scale=alt.Scale(zero=True)), y2=alt.datum(0),
        tooltip=[alt.Tooltip("From:Q", format=".3f"), alt.Tooltip("To:Q", format=".3f"), alt.Tooltip("Share:Q", title="Share (%)", format=".2f")])
    lines = pd.DataFrame(marks, columns=["Name", "Value"])
    rules = alt.Chart(lines).mark_rule(strokeWidth=2).encode(x="Value:Q", color=alt.Color("Name:N", scale=alt.Scale(domain=[m[0] for m in marks], range=[INK, SUN][:len(marks)]), legend=alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeWidth=3)),
                                                          tooltip=["Name:N", alt.Tooltip("Value:Q", format=".3f")])
    return finish(bars + rules if len(lines) else bars, height)


def cumulative(values, output, height=230):
    """Share of candidates that reach at least each value."""
    v = np.sort(values)
    i = np.unique(np.linspace(0, len(v) - 1, 200).astype(int))
    t = pd.DataFrame({"Value": v[i], "Share": 100 * (1 - i / len(v))})
    return finish(alt.Chart(t).mark_line(strokeWidth=2.2, color="#0B6E60", interpolate="step-after").encode(
        x=alt.X("Value:Q", title=output_title(output), scale=alt.Scale(zero=False, nice=False), axis=alt.Axis(tickCount=7)), y=alt.Y("Share:Q", title="Candidates at or above (%)", axis=alt.Axis(tickCount=5)),
        tooltip=[alt.Tooltip("Value:Q", title=output_title(output), format=".3f"), alt.Tooltip("Share:Q", title="At or above (%)", format=".1f")]), height)


def short(key):
    return OUTPUT_BY_KEY[key].symbol if key in OUTPUT_BY_KEY else BY_KEY[key].name


def correlation(matrix, rows, columns):
    t = matrix.loc[rows, columns].reset_index(names="Row").melt("Row", var_name="Column", value_name="r").dropna()
    t["Row"], t["Column"], t["r"] = t.Row.map(short), t.Column.map(short), t.r.where(t.r.abs() >= 0.005, 0.0)
    base = alt.Chart(t).encode(x=alt.X("Column:N", sort=[short(c) for c in columns], title=None, axis=alt.Axis(labelAngle=0 if len(columns) < 6 else -40, orient="top")), y=alt.Y("Row:N", sort=[short(r) for r in rows], title=None))
    cells = base.mark_rect(stroke=GROUND, strokeWidth=2).encode(color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, -0.5, 0, 0.5, 1], range=DIVERGING), legend=alt.Legend(title="Correlation", gradientLength=160, orient="right")),
                                                               tooltip=["Row:N", "Column:N", alt.Tooltip("r:Q", title="Correlation", format="+.2f")])
    text = base.mark_text(fontSize=12).encode(text=alt.Text("r:Q", format="+.2f"), color=alt.condition("abs(datum.r) > 0.72", alt.value("white"), alt.value(INK)),
                                                opacity=alt.value(alt.ExprRef("bandwidth('x') < 38 ? 0 : 1")))           # narrow cells: the value is in the tooltip and the table
    return finish(cells + text, 34 * len(rows) + 10)


def influence_bars(t, title="Share of variance (%)"):
    """Total index as bar with its range, first-order index as a dark tick."""
    t = t.assign(Name=t.Input.map(short), Alone=t.First.clip(lower=0))
    y = alt.Y("Name:N", sort=list(t.Name), title=None)
    tip = [alt.Tooltip("Name:N", title="Input"), alt.Tooltip("Total:Q", title="Total (%)", format=".1f"), alt.Tooltip("Total_low:Q", title="from", format=".1f"), alt.Tooltip("Total_high:Q", title="to", format=".1f"), alt.Tooltip("First:Q", title="Alone (%)", format=".1f")]
    base = alt.Chart(t)
    return finish(base.mark_bar(color=TEAL, opacity=0.85, height=14, cornerRadiusEnd=3).encode(x=alt.X("Total:Q", title=title, axis=alt.Axis(tickCount=6)), y=y, tooltip=tip)
                  + base.mark_rule(color=INK, strokeWidth=1.2).encode(x="Total_low:Q", x2="Total_high:Q", y=y) + base.mark_tick(color=INK, thickness=3, height=18).encode(x="Alone:Q", y=y, tooltip=tip), 26 * len(t) + 20)


def simple_bars(t, name, value, title, color=TEAL, format=".3f"):
    y = alt.Y(f"{name}:N", sort=list(t[name]), title=None)
    return finish(alt.Chart(t).mark_bar(color=color, opacity=0.85, height=14, cornerRadiusEnd=3).encode(x=alt.X(f"{value}:Q", title=title, axis=alt.Axis(tickCount=6)), y=y, tooltip=[f"{name}:N", alt.Tooltip(f"{value}:Q", format=format)]), 26 * len(t) + 20)


def beeswarm(t, order, output, units):
    """t: Input, Value, Position (0 low, 1 high in the study), SHAP, Configuration. Dots are stacked where many values are equal."""
    t = t.copy()
    width = max(np.ptp(t.SHAP), 1e-12) / 60
    t["Bin"] = (t.SHAP / width).round()
    t["Place"] = t.groupby(["Input", "Bin"]).cumcount()
    t["Place"] = (t.Place + 1) // 2 * np.where(t.Place % 2, 1, -1)
    t["Offset"] = (t.Place / max(1, t.Place.abs().max())).clip(-1, 1) * min(1.0, t.Place.abs().max() / 6)
    t["Name"] = t.Input.map(short)
    t["Shown"] = [number(BY_KEY[k].from_model(v, units[k])) + ("" if units[k] in ("fraction", "ratio") else " " + units[k]) for k, v in zip(t.Input, t.Value)]
    return finish(alt.layer(
        alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=GREY).encode(x="z:Q"),
        alt.Chart(t).mark_circle(size=34, opacity=0.9).encode(
            x=alt.X("SHAP:Q", title=f"SHAP value: change of predicted {OUTPUT_BY_KEY[output].symbol} ({OUTPUT_BY_KEY[output].error_unit})", axis=alt.Axis(tickCount=7)), y=alt.Y("Name:N", sort=[short(k) for k in order], title=None), yOffset=alt.YOffset("Offset:Q", scale=alt.Scale(domain=[-1.6, 1.6])),
            color=alt.Color("Position:Q", scale=alt.Scale(domain=[0, 0.5, 1], range=[SUN, "#6F9F86", "#123D5A"]), legend=alt.Legend(title="Value of the input in your range", orient="top", values=[0, 0.5, 1], labelExpr="{'0': 'low', '0.5': 'middle', '1': 'high'}[toString(datum.value)]", gradientLength=200)),
            tooltip=[alt.Tooltip("Name:N", title="Input"), alt.Tooltip("Shown:N", title="Value"), alt.Tooltip("SHAP:Q", format="+.3f"), alt.Tooltip("Configuration:Q", title="Configuration")])), 34 * len(order) + 30)


def dependence(t, key, unit, output, color_key=None, color_unit=None, height=300):
    p = BY_KEY[key]
    t = t.assign(x=p.from_model(t.Value.to_numpy(), unit))
    shade = alt.value(TEAL)
    if color_key:
        shade = alt.Color("Other:Q", scale=alt.Scale(type="log" if BY_KEY[color_key].log else "linear", range=[SUN, "#123D5A"]), legend=alt.Legend(title=input_title(color_key, color_unit), orient="top", gradientLength=200, format="~g", tickCount=4))
    return finish(alt.Chart(t).mark_circle(size=55, opacity=0.9).encode(x=input_axis(key, unit, t.x.min(), t.x.max()), y=alt.Y("SHAP:Q", title=f"SHAP value ({OUTPUT_BY_KEY[output].error_unit})", axis=alt.Axis(tickCount=5)),
                  color=shade, tooltip=[alt.Tooltip("x:Q", title=input_title(key, unit), format=".4~g"), alt.Tooltip("SHAP:Q", format="+.3f")]), height)


def effect_bars(t, title):
    """Change from the lowest to the highest value of an input, one bar for each condition. t: Name, Change, Low, High (lowest and highest point of the curve, from its start), Text."""
    t = t.assign(Kind=np.where(t.Change >= 0, "Increase", "Decrease"), Edge=t.High)
    turning = t[(t.Low < t.Change.clip(upper=0) - 1e-9) | (t.High > t.Change.clip(lower=0) + 1e-9)]
    low, high = min(t.Low.min(), 0), max(t.High.max(), 0)
    width = max(high - low, 1e-9)
    y, x = alt.Y("Name:N", sort=list(t.Name), title=None), lambda f: alt.X(f, title=title, scale=alt.Scale(domain=[low - 0.04 * width, high + 0.3 * width], nice=False), axis=alt.Axis(tickCount=5))
    tip = [alt.Tooltip("Name:N", title="Condition"), alt.Tooltip("Text:N", title="Change"), alt.Tooltip("Low:Q", title="Lowest point, from the start", format="+.3~f"), alt.Tooltip("High:Q", title="Highest point, from the start", format="+.3~f")]
    return finish(alt.Chart(t).mark_bar(height=18).encode(x=x("Change:Q"), y=y, tooltip=tip, color=alt.Color("Kind:N", scale=alt.Scale(domain=["Increase", "Decrease"], range=[TEAL, ORANGE]), legend=alt.Legend(title=None, orient="top")))
                  + alt.Chart(turning).mark_rule(color=INK, strokeWidth=1.4).encode(x=x("Low:Q"), x2="High:Q", y=y) + alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=MUTED).encode(x=x("z:Q"))
                  + alt.Chart(t).mark_text(align="left", dx=7, color=INK, fontWeight="bold", fontSize=13).encode(x=x("Edge:Q"), y=y, text="Text:N"), 36 * len(t) + 75)


def grouped(t, groups, title, level_title, output, few):
    """Average SHAP value in groups. t: Name (group of the input), Level (group of the second input), Mean, Median, Candidates."""
    levels = list(dict.fromkeys(t.Level))
    t = t[t.Candidates > 0].assign(Size=lambda q: np.where(q.Candidates < few, f"Fewer than {few} candidates", f"{few} or more candidates"))
    x, y = alt.X("Name:N", sort=groups, title=title, axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, ': ')")), alt.Y("Mean:Q", title=f"Mean SHAP value ({OUTPUT_BY_KEY[output].error_unit})", axis=alt.Axis(tickCount=5))
    legend = alt.Legend(title=level_title, orient="top", symbolType="stroke", symbolStrokeWidth=3, columns=COLUMNS) if level_title else None
    color = alt.Color("Level:N", sort=levels, scale=alt.Scale(domain=levels, range=CONDITIONS if len(levels) > 1 else [TEAL]), legend=legend)
    dash = alt.StrokeDash("Level:N", sort=levels, scale=alt.Scale(domain=levels, range=DASHES[:len(levels)]), legend=legend)
    tip = [alt.Tooltip("Name:N", title=title), *([alt.Tooltip("Level:N", title=level_title)] if level_title else []), alt.Tooltip("Mean:Q", format="+.3f"), alt.Tooltip("Median:Q", format="+.3f"), alt.Tooltip("Candidates:Q")]
    base = alt.Chart(t)
    return finish(alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=GREY).encode(y="z:Q") + base.mark_line(strokeWidth=2.2).encode(x=x, y=y, color=color, strokeDash=dash)
                  + base.transform_filter(alt.datum.Candidates >= few).mark_point(size=90, filled=True, opacity=1).encode(x=x, y=y, color=color, tooltip=tip)
                  + base.transform_filter(alt.datum.Candidates < few).mark_point(size=90, filled=False, fill=GROUND, strokeWidth=2, opacity=1).encode(x=x, y=y, color=color, tooltip=tip), 300)


def waterfall(names, values, base, final, output):
    """How a prediction is built up from the average of the study, the largest steps first."""
    order = np.argsort(-np.abs(values), kind="stable")
    ends = base + np.cumsum(values[order])
    t = pd.DataFrame({"Name": ["Average of the study"] + [names[i] for i in order] + ["This configuration"], "From": [base, base, *ends[:-1], final], "To": [base, *ends, final],
                      "Change": [0, *values[order], 0], "Kind": ["Level"] + ["Raises" if v > 0 else "Lowers" for v in values[order]] + ["Level"]})
    y = alt.Y("Name:N", sort=list(t.Name), title=None)
    color = alt.Color("Kind:N", scale=alt.Scale(domain=["Raises", "Lowers"], range=[TEAL, ORANGE]), legend=alt.Legend(title=None, orient="top"))
    low, high = min(t.From.min(), t.To.min()), max(t.From.max(), t.To.max())
    pad = 0.12 * max(high - low, 1e-9)
    x = lambda f: alt.X(f, title=f"Predicted {output_title(output)}", scale=alt.Scale(domain=[low - pad, high + pad], nice=False), axis=alt.Axis(tickCount=6))
    steps, ends_only = t[t.Kind != "Level"], t[t.Kind == "Level"]
    return finish(alt.Chart(steps).mark_bar(height=14, cornerRadius=2).encode(x=x("From:Q"), x2="To:Q", y=y, color=color, tooltip=["Name:N", alt.Tooltip("Change:Q", format="+.3f")])
                  + alt.Chart(steps.assign(Edge=steps[["From", "To"]].max(axis=1))).mark_text(align="left", dx=5, color=INK, fontSize=12).encode(x=x("Edge:Q"), y=y, text=alt.Text("Change:Q", format="+.2f"))
                  + alt.Chart(ends_only).mark_point(size=130, filled=True, color=INK, opacity=1).encode(x=x("To:Q"), y=y, tooltip=["Name:N", alt.Tooltip("To:Q", format=".3f")])
                  + alt.Chart(ends_only).mark_text(align="left", dx=10, color=INK, fontSize=12, fontWeight="bold").encode(x=x("To:Q"), y=y, text=alt.Text("To:Q", format=".2f")), 25 * len(t) + 20)


def _cells(surface, output, units):
    a, b = (BY_KEY[k].from_model(v, units[k]) for k, v in zip(surface.keys, (surface.x1, surface.x2)))

    def edges(v, log):
        u = np.log10(v) if log else np.asarray(v, float)
        e = np.r_[u[0], (u[1:] + u[:-1]) / 2, u[-1]]
        return 10 ** e if log else e
    ea, eb = (edges(v, BY_KEY[k].log) for k, v in zip(surface.keys, (a, b)))
    i, j = (m.ravel() for m in np.meshgrid(np.arange(len(a)), np.arange(len(b))))
    return a, b, pd.DataFrame({"x": ea[i], "x_end": ea[i + 1], "y": eb[j], "y_end": eb[j + 1], "x_mid": a[i], "y_mid": b[j], "Value": surface.Z[output].ravel()})


def heatmap(surface, output, units, points=(), height=430):
    """points: [(name, x1, x2)] in training units. Cells without a supported prediction stay empty and are hatched grey."""
    (k1, k2), (a, b, t) = surface.keys, _cells(surface, output, units)
    x, y = input_axis(k1, units[k1], a[0], a[-1]), input_axis(k2, units[k2], b[0], b[-1], channel=alt.Y, field="y:Q")
    tip = [alt.Tooltip("x_mid:Q", title=input_title(k1, units[k1]), format=".4~g"), alt.Tooltip("y_mid:Q", title=input_title(k2, units[k2]), format=".4~g"), alt.Tooltip("Value:Q", title=output_title(output), format=".3f")]
    good, empty = t[t.Value.notna()], t[t.Value.isna()]
    layers = [alt.Chart(good).mark_rect(strokeWidth=0.6).encode(x=x, x2="x_end:Q", y=y, y2="y_end:Q", color=alt.Color("Value:Q", scale=alt.Scale(range=HEAT, zero=False), legend=alt.Legend(title=output_title(output), gradientLength=240)),
                                                             stroke=alt.Stroke("Value:Q", scale=alt.Scale(range=HEAT, zero=False), legend=None), tooltip=tip)]
    if len(empty):
        layers.append(alt.Chart(empty).mark_rect(color="#DAD5C8", opacity=0.7).encode(x=x, x2="x_end:Q", y=y, y2="y_end:Q", tooltip=alt.value("No supported prediction")))
    if points:
        m = pd.DataFrame([(n, BY_KEY[k1].from_model(p, units[k1]), BY_KEY[k2].from_model(q, units[k2])) for n, p, q in points], columns=["Name", "px", "py"])
        m = m[m.px.between(a[0] * (1 - 1e-9) if a[0] > 0 else a[0], a[-1] * (1 + 1e-9)) & m.py.between(b[0] * (1 - 1e-9) if b[0] > 0 else b[0], b[-1] * (1 + 1e-9))]
        shapes = alt.Shape("Name:N", scale=alt.Scale(domain=list(m.Name), range=["circle", "cross", "diamond", "triangle-up", "square"][:len(m)]), legend=alt.Legend(title=None, orient="top", symbolFillColor=SUN, symbolStrokeColor=INK))
        layers.append(alt.Chart(m).mark_point(size=150, filled=True, fill=SUN, stroke=INK, strokeWidth=1.5, opacity=1).encode(x=alt.X("px:Q"), y=alt.Y("py:Q"), shape=shapes, tooltip=["Name:N"]))
    return finish(alt.layer(*layers).resolve_scale(stroke="independent", shape="independent"), height)


def plotly_map(surface, output, units, kind="contour", height=520):
    """Contour lines or a surface that can be turned. Logarithmic inputs keep their logarithmic axis."""
    import plotly.graph_objects as go
    (k1, k2), a, b = surface.keys, *(BY_KEY[k].from_model(v, units[k]) for k, v in zip(surface.keys, (surface.x1, surface.x2)))
    shades = HEAT[:4] if kind == "contour" else HEAT          # lighter, so that the numbers on the lines stay readable
    scale_colors = [[i / (len(shades) - 1), c] for i, c in enumerate(shades)]
    hover = f"{input_title(k1, units[k1])}: %{{x:.4~g}}<br>{input_title(k2, units[k2])}: %{{y:.4~g}}<br>{output_title(output)}: %{{z:.3f}}<extra></extra>"
    axis = lambda k, v: {"title": {"text": input_title(k, units[k])}, "gridcolor": GRID, "color": MUTED, **({"automargin": True} if kind == "contour" else {}), **({"type": "log", "tickvals": ticks(v[0], v[-1], True), "ticktext": [number(q) for q in ticks(v[0], v[-1], True)]} if BY_KEY[k].log else {})}
    z = surface.Z[output]
    if kind == "contour":
        trace = go.Contour(x=a, y=b, z=z, colorscale=scale_colors, ncontours=14, contours={"showlabels": True, "labelfont": {"size": 12, "color": INK}}, line={"color": INK, "width": 0.7}, hovertemplate=hover, colorbar={"title": {"text": output_title(output)}}, connectgaps=False)
        layout = {"xaxis": axis(k1, a), "yaxis": axis(k2, b), "plot_bgcolor": "#DAD5C8"}
    else:
        trace = go.Surface(x=a, y=b, z=z, colorscale=scale_colors, hovertemplate=hover, colorbar={"title": {"text": output_title(output)}}, contours={"z": {"show": True, "color": INK, "width": 1}}, connectgaps=False)
        layout = {"scene": {"xaxis": axis(k1, a), "yaxis": axis(k2, b), "zaxis": {"title": {"text": output_title(output)}, "gridcolor": GRID, "color": MUTED}, "camera": {"eye": {"x": -1.7, "y": -1.7, "z": 0.9}, "center": {"x": 0, "y": 0, "z": -0.15}}}}
    return go.Figure(trace).update_layout(height=height, margin={"l": 70, "r": 10, "t": 20, "b": 60} if kind == "contour" else {"l": 0, "r": 10, "t": 0, "b": 20}, paper_bgcolor=GROUND, font={"family": "Source Sans, sans-serif", "color": INK, "size": 13}, **layout)


def film_boxes(t, output, height=210):
    """t: Film, Value."""
    return finish(alt.Chart(t).mark_boxplot(size=26, extent="min-max", median={"color": "white", "strokeWidth": 2}).encode(
        y=alt.Y("Film:N", title=None), x=alt.X("Value:Q", title=output_title(output), axis=alt.Axis(tickCount=7)), color=alt.Color("Film:N", scale=alt.Scale(domain=list(FILM_COLORS), range=list(FILM_COLORS.values())), legend=None)), height)


def stacked_steps(t, height=190):
    """Contributions of Voc, Jsc and FF to a PCE difference. t: Pair, Part, Value (log percent)."""
    return finish(alt.Chart(t).mark_bar(height=22, stroke=GROUND, strokeWidth=2).encode(
        y=alt.Y("Pair:N", title=None, sort=list(dict.fromkeys(t.Pair))), x=alt.X("Value:Q", title="Contribution to 100·ln(PCE ratio)", axis=alt.Axis(tickCount=7)),
        color=alt.Color("Part:N", sort=["Voc", "Jsc", "FF"], scale=alt.Scale(domain=["Voc", "Jsc", "FF"], range=[INK, "#8A96A8", SUN]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["Pair:N", "Part:N", alt.Tooltip("Value:Q", format="+.1f")]), height)


def interval_plot(t, output):
    """t: Name, Value, Low, High."""
    y = alt.Y("Name:N", sort=list(t.Name), title=None)
    x = lambda f: alt.X(f, title=output_title(output), scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=6))
    tip = ["Name:N", alt.Tooltip("Value:Q", format=".3f"), alt.Tooltip("Low:Q", format=".3f"), alt.Tooltip("High:Q", format=".3f")]
    return finish(alt.Chart(t).mark_rule(strokeWidth=3, color=TEAL, opacity=0.55).encode(x=x("Low:Q"), x2="High:Q", y=y, tooltip=tip) + alt.Chart(t).mark_point(size=90, filled=True, color=INK, opacity=1).encode(x=x("Value:Q"), y=y, tooltip=tip), 32 * len(t) + 20)


def reached(t):
    """How much of the highest value one candidate reaches. t: Output, Part (Reached or Shortfall), Percent."""
    y = alt.Y("Output:N", sort=list(dict.fromkeys(t.Output)), title=None)
    bars = alt.Chart(t).mark_bar(height=18, stroke=GROUND, strokeWidth=1.5).encode(
        x=alt.X("Percent:Q", title="Percent of the highest value found", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(tickCount=6)), y=y, order=alt.Order("Part:N"),
        color=alt.Color("Part:N", scale=alt.Scale(domain=["Reached", "Shortfall"], range=[TEAL, SUN]), legend=alt.Legend(title=None, orient="top")), tooltip=["Output:N", "Part:N", alt.Tooltip("Percent:Q", format=".2f")])
    text = alt.Chart(t[t.Part == "Reached"]).mark_text(align="right", dx=-6, color=INK, fontWeight="bold").encode(x="Percent:Q", y=y, text=alt.Text("Percent:Q", format=".1f"))
    return finish(bars + text, 30 * t.Output.nunique() + 75)


def scores(t, title):
    """Score of the selected candidate and its competitors. t: Name, Score, Selected."""
    y, t = alt.Y("Name:N", sort=list(t.Name), title=None), t.assign(Kind=np.where(t.Selected, "Selected", "Not selected"))
    bars = alt.Chart(t).mark_bar(height=16).encode(x=alt.X("Score:Q", title=title, axis=alt.Axis(tickCount=6)), y=y, tooltip=["Name:N", alt.Tooltip("Score:Q", format=".4f"), "Kind:N"],
                                                   color=alt.Color("Kind:N", scale=alt.Scale(domain=["Selected", "Not selected"], range=[TEAL, GREY]), legend=alt.Legend(title=None, orient="top")))
    return finish(bars + alt.Chart(t).mark_text(align="left", dx=5, color=INK).encode(x="Score:Q", y=y, text=alt.Text("Score:Q", format=".2f")), 26 * len(t) + 75)


def parity(t, output, height=360):
    """t: SCAPS, Model, Simulation_ID."""
    low, high = min(t.SCAPS.min(), t.Model.min()), max(t.SCAPS.max(), t.Model.max())
    line = alt.Chart(pd.DataFrame({"v": [low, high]})).mark_line(color=INK, strokeWidth=1.2).encode(x=alt.X("v:Q"), y=alt.Y("v:Q"))
    return finish(alt.Chart(t).mark_circle(size=26, color=TEAL, opacity=0.55).encode(
        x=alt.X("SCAPS:Q", title=f"SCAPS {output_title(output)}", scale=alt.Scale(zero=False)), y=alt.Y("Model:Q", title=f"Predicted {output_title(output)}", scale=alt.Scale(zero=False)),
        tooltip=["Simulation_ID:N", alt.Tooltip("SCAPS:Q", format=".3f"), alt.Tooltip("Model:Q", format=".3f")]) + line, height)


def design_scatter(t, x, y, names, height=380):
    """Robust designs. t: one row per design with the criteria x and y, Kind and Design."""
    order = ["Other designs", "Pareto-optimal", "Balanced design"]
    return finish(alt.Chart(t).mark_circle(stroke=GROUND, strokeWidth=1, opacity=1).encode(
        x=alt.X(f"{x}:Q", title=names[x], scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=6)), y=alt.Y(f"{y}:Q", title=names[y], scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=6)),
        color=alt.Color("Kind:N", scale=alt.Scale(domain=order, range=[GREY, TEAL, SUN]), legend=alt.Legend(title=None, orient="top", columns=alt.ExprRef("width < 420 ? 2 : 3"), symbolStrokeWidth=0)),
        size=alt.Size("Kind:N", scale=alt.Scale(domain=order, range=[40, 90, 200]), legend=None), order=alt.Order("Rank:Q"),
        tooltip=[alt.Tooltip("Design:N"), *(alt.Tooltip(f"{c}:Q", title=names[c], format=".3f") for c in dict.fromkeys((x, y)))]), height)


def shares(t, height=150):
    """How often each film is the best. t: Film, Share."""
    return finish(alt.Chart(t).mark_bar(height=26, stroke=GROUND, strokeWidth=2).encode(
        x=alt.X("Share:Q", title="Share of the conditions in which the film is the best (%)", scale=alt.Scale(domain=[0, 100]), stack="zero"), color=alt.Color("Film:N", scale=alt.Scale(domain=list(FILM_COLORS), range=list(FILM_COLORS.values())), legend=alt.Legend(title=None, orient="top")),
        order=alt.Order("Film:N"), tooltip=["Film:N", alt.Tooltip("Share:Q", format=".1f")]), height)


@cache
def _fonts():
    import vl_convert
    vl_convert.register_font_directory(str(FONTS))


def picture(chart, kind="png", width=720):
    """PNG (300 dpi at 6 inch width) or SVG of an Altair chart, with the fonts of the PDF report."""
    import vl_convert
    _fonts()
    spec = chart.properties(width=width).configure(font="STIX Two Text", background="white").to_dict()
    return vl_convert.vegalite_to_png(spec, scale=2.5) if kind == "png" else vl_convert.vegalite_to_svg(spec).encode("utf8")


def both_pictures(chart):
    """{"png": ..., "svg": ...}. The chart is drawn once and the PNG is made from the SVG, which is faster than two calls of picture()."""
    import vl_convert
    svg = picture(chart, "svg")
    return {"png": vl_convert.svg_to_png(svg.decode("utf8"), scale=2.5), "svg": svg}


