"""Step 3: recommended configurations, trade-offs, comparison, run summary and downloads."""
from html import escape

import altair as alt
import streamlit as st

from components import graphics
from src import exporting
from src.formatting import number, output, output_with_unit, with_unit
from src.parameters import BY_KEY, OUTPUT_BY_KEY, OUTPUTS, PARAMETERS, REBUILT

CLOUD = 2_000           # grey points in the chart


def results(run):
    headline, explanation = exporting.verdict(run)
    with st.container(key="verdict"):
        st.header(headline, anchor=False)
        st.markdown(explanation)
    warned = run.settings.warnings()
    if warned:
        outside = len(run.inputs) - int(run.inside.sum())
        action = "They may be recommended, because you allowed it." if run.settings.allow_extrapolation else "They are in the full download but are not recommended."
        st.warning(f"**Extrapolation risk.** {outside:,} of {len(run.inputs):,} candidates lie outside the trained ranges "
                   f"({', '.join(BY_KEY[k].name.lower() for k in warned)}). {action}")
    if run.optimum is not None:
        _main_card(run)
        _individual(run)
        if run.optimum.balanced is not None:
            _trade_offs(run)
        _comparison(run)
    _summary(run)
    _downloads(run)
    st.subheader("How to read these results", anchor=False)
    st.markdown("\n".join(f"- {n}" for n in exporting.caveats(run)))


def _outputs_html(run, row):
    cells = []
    for o in OUTPUTS:
        picked = " picked" if o.key in run.settings.objectives else ""
        cells.append(f'<div class="output{picked}"><dt>{o.symbol}</dt><dd>{output(run.outputs[o.key].iloc[row], o)}<small>{"%" if o.unit == "%" else " " + o.unit}</small></dd>'
                     f'<dd class="err">typical error ±{o.typical_error:g} {o.error_unit}</dd></div>')
    return f'<dl class="outputs">{"".join(cells)}</dl>'


def _main_card(run):
    o = run.optimum
    row = o.balanced if o.balanced is not None else o.best[o.objectives[0]]
    title = "Best balance" if o.balanced is not None else f"Best {OUTPUT_BY_KEY[o.objectives[0]].symbol}"
    if o.balanced is not None and o.common_exists:
        title = "Common high-performing configuration"
    with st.container(border=True, key="main_card"):
        st.subheader(title, anchor=False)
        st.caption(f"Machine-learning prediction for candidate {row + 1:,} of {len(run.inputs):,}")
        st.html(_outputs_html(run, row))
        direct, rebuilt = run.outputs.PCE_pct.iloc[row], run.outputs[REBUILT].iloc[row]
        st.html(f'<p class="check">PCE check: predicted directly <b>{direct:.2f}%</b>, calculated from Voc × Jsc × FF <b>{rebuilt:.2f}%</b>, difference {abs(direct - rebuilt):.2f} points.</p>')
        picture, values = st.columns([1, 2.3], gap="large", vertical_alignment="center")
        with picture:
            p, unit = BY_KEY["Thickness_um"], run.settings.entered["Thickness_um"][2]
            t = float(run.inputs.Thickness_um.iloc[row])
            graphics.cell_to_scale(t, with_unit(p.from_model(t, unit), unit))
        items = "".join(f"<div><dt>{p.name}</dt><dd>{with_unit(p.from_model(run.inputs[p.key].iloc[row], u), u)}</dd></div>"
                        for p in PARAMETERS for u in [run.settings.entered[p.key][2]])
        values.html(f'<dl class="inputs">{items}</dl>')


def _html_table(head, body, css):
    """body: rows of (cells, row class). A cell is text or (text, class)."""
    cell = lambda c, tag="td": f'<{tag}{" class=" + chr(34) + c[1] + chr(34) if isinstance(c, tuple) else ""}>{escape(c[0] if isinstance(c, tuple) else c)}</{tag}>'
    rows = "".join(f'<tr class="{k}"><th scope="row">{escape(r[0])}</th>{"".join(cell(c) for c in r[1:])}</tr>' for r, k in body)
    return f'<div class="scroll"><table class="{css}"><thead><tr>{"".join(f"<th scope=col>{escape(h)}</th>" for h in head)}</tr></thead><tbody>{rows}</tbody></table></div>'


def _individual(run):
    st.subheader("Individual best results", anchor=False)
    st.markdown("The candidate with the highest prediction for each selected objective. The other outputs belong to the same candidate.")
    body = []
    for k, r in run.optimum.best.items():
        o = OUTPUT_BY_KEY[k]
        body.append(([f"Best {o.symbol}", (output_with_unit(run.outputs[k].iloc[r], o), "peak")]
                     + [output(run.outputs[q.key].iloc[r], q) for q in OUTPUTS] + [f"{r + 1:,}"], ""))
    st.html(_html_table(["Objective", "Maximum predicted value"] + [f"{o.symbol} ({o.unit})" for o in OUTPUTS] + ["Candidate"], body, "results"))
    st.caption("The 12 input values of each one are in the comparison below.")


def _trade_offs(run):
    o = run.optimum
    st.subheader("Pareto-optimal alternatives", anchor=False)
    many = "1 candidate is" if len(o.pareto) == 1 else f"{len(o.pareto):,} candidates are"
    st.markdown(f"{many} Pareto-optimal: no other candidate is at least as good in every selected objective and better in one. Moving between them always means giving something up.")
    chart, text = st.columns([1.5, 1], gap="large")
    with chart:
        _chart(run)
    with text:
        if o.alternatives:
            st.html('<ul class="alts">' + "".join(f"<li><b>Alternative {i}</b><span>{exporting.trade_off(run, r)}</span></li>" for i, r in enumerate(o.alternatives, 1)) + "</ul>")
            st.caption("Compared with the best balance. Listed are Pareto-optimal candidates that differ clearly from each other and gain more than the typical model error.")
        else:
            st.markdown("No other Pareto-optimal candidate gains more than the typical model error, so the best balance is the only practical choice here.")


def _chart(run):
    o, name = run.optimum, lambda k: f"{OUTPUT_BY_KEY[k].symbol} ({OUTPUT_BY_KEY[k].unit})"
    x, y = o.objectives[:2]
    if len(o.objectives) > 2:
        pairs = [(a, b) for i, a in enumerate(o.objectives) for b in o.objectives[i + 1:]]
        x, y = st.selectbox("Outputs to compare", pairs, format_func=lambda q: f"{OUTPUT_BY_KEY[q[0]].symbol} and {OUTPUT_BY_KEY[q[1]].symbol}")
    eligible = run.eligible.nonzero()[0]
    named = {r: t for t, r in run.recommended()}
    # (legend entry, rows, colour, point size), drawn from back to front
    layers = [("Candidates", list(eligible[:CLOUD]), "#B9B3A3", 14), ("Pareto-optimal", [r for r in o.pareto if r not in named], "#1B9E87", 60),
              ("Compared below", [r for r in named if r != o.balanced], "#12233D", 100), ("Best balance", [o.balanced], "#E3A32B", 170)]
    tip = [alt.Tooltip("Name", title="Configuration"), alt.Tooltip(x, title=name(x), format=".3f"), alt.Tooltip(y, title=name(y), format=".3f")]
    color = alt.Color("Kind", scale=alt.Scale(domain=[q[0] for q in layers], range=[q[2] for q in layers]),
                      legend=alt.Legend(title=None, orient="top", columns=2, symbolOpacity=1, symbolStrokeWidth=0))
    marks = []
    for kind, rows, _, size in layers:
        points = run.outputs.iloc[rows][[x, y]].assign(Kind=kind, Name=[named.get(r, f"Candidate {r + 1:,}") for r in rows])
        front = kind != "Candidates"
        marks.append(alt.Chart(points).mark_circle(size=size, opacity=1 if front else 0.45, stroke="#12233D" if kind == "Best balance" else "#FBF9F3", strokeWidth=1.5 if front else 0)
                     .encode(x=alt.X(x, title=name(x), scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=6)), y=alt.Y(y, title=name(y), scale=alt.Scale(zero=False)), color=color, tooltip=tip))
    plot = (alt.layer(*marks).properties(height=380).configure(font="Source Sans, sans-serif").configure_view(stroke=None).configure_legend(labelFontSize=13, labelColor="#12233D")
            .configure_axis(gridColor="#ECE7DB", domainColor="#B9B3A3", tickColor="#B9B3A3", labelColor="#47566B", titleColor="#12233D", labelFontSize=13, titleFontSize=13))
    st.altair_chart(plot, theme=None, width="stretch", alt=f"Predicted {name(y)} against {name(x)}, with the Pareto-optimal candidates highlighted")
    if len(eligible) > CLOUD:
        st.caption(f"Grey points: the first {CLOUD:,} of {len(eligible):,} candidates. The Pareto set uses all of them.")


def _comparison(run):
    st.subheader("Compare configurations", anchor=False)
    table = exporting.comparison(run)
    peak = {(OUTPUT_BY_KEY[k].symbol, r) for k, r in run.optimum.best.items()}
    rows = [r for _, r in run.recommended()]
    body = [([("Inputs"), ""] + [""] * len(rows), "section")]
    for i, line in enumerate(table.to_numpy().tolist()):
        if i == len(PARAMETERS):
            body.append((["Predicted outputs", ""] + [""] * len(rows), "section"))
        symbol = line[0].removeprefix("Predicted ")
        body.append((line[:2] + [(v, "peak") if (symbol, r) in peak else v for v, r in zip(line[2:], rows)], ""))
    st.html(_html_table(list(table.columns), body, "results wide"))
    st.caption("Green: highest predicted value among all candidates considered. Units are the ones you selected.")


def _summary(run):
    st.subheader("Optimisation summary", anchor=False)
    facts = dict(exporting.summary_rows(run))
    big = [("Candidates requested", "requested"), ("Candidates generated", "generated"), ("Candidates evaluated", "evaluated"), ("Considered for recommendation", "considered")]
    st.html('<ol class="counts">' + "".join(f"<li><b>{facts.pop(k)}</b><span>{t}</span></li>" for k, t in big) + "</ol>")
    s, n = run.settings, len(run.inputs)
    dropped, outside = n - int(run.plausible.sum()), int((run.plausible & ~run.inside).sum())
    reasons = [f"{dropped:,} failed a physical check, for example a predicted current of zero"] if dropped else []
    if outside and not s.allow_extrapolation:
        reasons.append(f"{outside:,} more lie outside the trained ranges")
    if reasons:
        st.markdown(f"Not considered: {'; '.join(reasons)}. They stay in the full download, marked in their own columns.")
    st.html('<dl class="facts">' + "".join(f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in facts.items()) + "</dl>")
    with st.expander("Selected ranges and units"):
        warned = s.warnings()
        body = []
        for p in PARAMETERS:
            lo, hi, unit = s.entered[p.key]
            status = ("Beyond the trained range", "flag") if p.key in warned else "Fixed" if lo == hi else "Inside"
            body.append(([p.name, with_unit(lo, unit), with_unit(hi, unit), f"{number(p.from_model(p.low, unit))} to {with_unit(p.from_model(p.high, unit), unit)}", status], ""))
        st.html(_html_table(["Input", "Minimum", "Maximum", "Trained range", "Status"], body, "results"))


def _downloads(run):
    st.subheader("Downloads", anchor=False)
    stamp = f"solvanta_{len(run.inputs)}_seed{run.settings.seed}"
    with st.container(horizontal=True, key="downloads"):
        if run.optimum is not None:
            st.download_button("Best configurations (CSV)", lambda: exporting.best_csv(run), f"{stamp}_best.csv", "text/csv", on_click="ignore")
        st.download_button("All predictions (CSV)", lambda: exporting.all_csv(run), f"{stamp}_all.csv", "text/csv", on_click="ignore")
        st.download_button("Report (PDF)", lambda: exporting.pdf_report(run), f"{stamp}_report.pdf", "application/pdf", on_click="ignore")
    st.caption("Every file includes the ranges, units, seed, objectives and timing of this run.")
