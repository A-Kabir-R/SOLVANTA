"""Results: how the outputs change with one input. Averages, single configurations, scenarios and optima in one place."""
import numpy as np
import pandas as pd
import streamlit as st

from components import inspector, ui
from src import analysis, charts, findings, reference
from src.configuration import from_inputs
from src.formatting import output as out_text
from src.parameters import BY_KEY, OUTPUT_BY_KEY, REBUILT, TARGETS

AVERAGE, ONE = "Average over the study", "One configuration"
SHOW = ["Average", "Average and single candidates", "Single candidates", "Change from the start"]       # PDP, both, ICE, centred ICE


def response(run):
    st.header("How does performance change when one input changes?", anchor=False)
    keys = run.settings.variable
    view = ui.switch(run, "View", ["One input in detail", "All inputs side by side"], "response_view") if len(keys) > 1 else "One input in detail"
    if view == "All inputs side by side":
        _all_inputs(run)
    else:
        one_input(run, None, "response")


def _all_inputs(run):
    output = ui.pick_output(run, "overview_output")[0]
    o, u = OUTPUT_BY_KEY[output], ui.units(run)
    with st.skeleton(height=500):
        curves = {k: analysis.response(run, k, analysis.references(run, 60), points=15) for k in run.settings.variable}
        tables = {k: r.table(output) for k, r in curves.items()}
        low, high = min(t.Mean.min() for t in tables.values()), max(t.Mean.max() for t in tables.values())
        pad = 0.05 * (high - low)
        order = sorted(tables, key=lambda k: tables[k].Mean.min() - tables[k].Mean.max())
        st.markdown(f"**Average {o.symbol} against each input, all with the same vertical axis, the strongest first**")
        for group in [order[i:i + 3] for i in range(0, len(order), 3)]:
            for column, k in zip(st.columns(3), group):
                t = tables[k].assign(x=BY_KEY[k].from_model(tables[k].x.to_numpy(), u[k]), Value=tables[k].Mean, Series="Average").dropna(subset="Value")
                if len(t) > 1:
                    column.altair_chart(charts.curves(t, output, k, u[k], height=190, domain=[low - pad, high + pad]), theme=None, width="stretch", alt=f"Average {o.name} against {charts.short(k)}", key=ui.key(run, f"small_{output}_{k}"))
    ui._downloads(f"averages_{output}", pd.concat([t.assign(Input=k) for k, t in tables.items()]))
    flat = [charts.short(k).lower() for k in order if tables[k].Mean.max() - tables[k].Mean.min() < o.typical_error]
    ui.observations([f"Largest average change of {o.symbol}: {charts.short(order[0]).lower()}, {tables[order[0]].Mean.max() - tables[order[0]].Mean.min():.{o.decimals}f} {o.error_unit} between its lowest and highest point.",
                     f"Smaller than the typical model error on average: {', '.join(flat)}." if flat else None])
    st.caption(f"Each point is the average prediction of 60 representative candidates of your study, {sum(r.predictions for r in curves.values()):,} extra predictions in total. A flat average can hide opposite effects; the detailed view shows them.")


def one_input(run, key, name, compare=None, base=None):
    """Curves of one input with optional scenarios of a second one. base: a configuration that is held, instead of the choice between averages and configurations."""
    if base is not None:
        _curves(run, key, name, None, 1, base.name, base.table(), SHOW[0], ui.pick_output(run, f"{name}_output", every=True))
        return
    keys = run.settings.variable
    a, b = st.columns(2)
    if key is None:
        with a:
            key = ui.choose(run, "Input that changes", keys, f"{name}_input", form=charts.short, index=keys.index("Lifetime_ns") if "Lifetime_ns" in keys else 0)
    others = [k for k in keys if k != key]
    with b if name == "response" else a:
        second = ui.choose(run, "Compare at different values of", [None, *others], f"{name}_second", form=lambda k: "No comparison" if k is None else charts.short(k),
                           index=others.index(compare) + 1 if compare in others else 0)
    with st.container(horizontal=True, gap="large"):
        method = ui.switch(run, "Other inputs", [AVERAGE, ONE], f"{name}_method", help="Average: representative candidates of your study, each with its own other inputs. One configuration: all other inputs stay at one value.")
        count = ui.switch(run, "Number of values", [3, 4, 5], f"{name}_count") if second else 3
        show = ui.switch(run, "Show", SHOW, f"{name}_show") if method == AVERAGE and not second else SHOW[0]
        outputs = ui.pick_output(run, f"{name}_output", every=True)
    label, base = ui.pick_reference(run, f"{name}_reference") if method == ONE else ("the average over the study", None)
    _curves(run, key, name, second, count, label, base, show, outputs)


def _curves(run, key, name, second, count, label, base, show, outputs):
    u = ui.units(run)
    try:
        with st.skeleton(height=520 if len(outputs) > 1 else 400):
            levels = [float(v) for v in analysis.levels(run, second, count)] if second else [None]
            names = [findings.value_text(second, v, u[second]) for v in levels] if second else ["Average" if base is None else "This configuration"]
            curves = dict(zip(names, analysis.family(run, key, base, second, levels)))
            draw(run, key, name, curves, outputs, second, base, show, u)
    except analysis.Unavailable as reason:
        st.info(str(reason))
        return
    size = len(next(iter(curves.values())).base) + next(iter(curves.values())).left_out
    total = sum(r.predictions for r in curves.values())
    st.caption(f"{total:,} extra predictions of the trained model: {size:,} configuration{'s' if size > 1 else ''} × {analysis.CURVE_POINTS} grid points" + (f" × {len(levels)} values of {charts.short(second).lower()}" if second else "") + ". "
               + ("Evenly spread candidates of this study were used, not all of them." if base is None else f"Held: {label}."))
    _report(run, key, name, curves, outputs, second, base, u)
    points(run, key, name, curves, second, base, label, u)


def draw(run, key, name, curves, outputs, second, base, show, u, colors=None):
    p = BY_KEY[key]
    convert = lambda v: p.from_model(np.asarray(v, float), u[key])
    lo, hi = run.settings.ranges()[key]
    beyond = (float(convert([p.high])[0]), float(convert([hi])[0])) if hi > p.high * (1 + 1e-9) and lo < hi else None
    names = list(curves)

    def panel(o, height):
        centred = show == SHOW[3]
        lines, marks = [], []
        for n, r in curves.items():
            t = r.table(o)
            y = t.Mean.to_numpy()
            if centred:
                y = y - y[np.isfinite(y)][0]
            lines.append(pd.DataFrame({"x": convert(t.x), "Value": y, "Series": "Average" if base is None else "Prediction", "Level": n}))
            best = findings.best_point(key, u[key], t.x, t.Mean, o)
            if best and not centred:
                marks.append((float(convert([best["x"]])[0]), best["value"], f"Highest {OUTPUT_BY_KEY[o].symbol}" + (f" at {n}" if second else "")))
        table = pd.concat(lines)
        single = band = None
        if base is None and not second:
            r = curves[names[0]]
            if show == SHOW[0] and not r.population_changes:
                t = r.table(o)
                band = pd.DataFrame({"x": convert(t.x), "Low": t.P10, "High": t.P90}).dropna()
            elif show != SHOW[0]:
                first = np.isfinite(r.Y[o]).argmax(1)
                y = r.Y[o] - (r.Y[o][np.arange(len(first)), first][:, None] if centred else 0)
                order = np.argsort(np.where(np.isnan(r.Y[o]), np.inf, r.Y[o]).mean(1), kind="stable")
                pick = order[np.unique(np.linspace(0, len(order) - 1, 30).astype(int))]
                single = pd.DataFrame({"x": np.tile(convert(r.x), len(pick)), "Value": y[pick].ravel(), "Configuration": np.repeat(pick + 1, len(r.x))}).dropna()
        shown = table.dropna(subset="Value")
        scaps = _scaps(curves, second, base, key, o, convert)
        chart = charts.curves(shown, o, key, u[key], band=band, single=single, scaps=scaps, beyond=beyond,
                              marks=pd.DataFrame(marks, columns=["x", "Value", "Name"]) if show in SHOW[:2] else None, levels=names if second else None, level_title=charts.short(second) if second else None, colors=colors, height=height)
        ui.figure(chart, f"{name}_{key}_{o}" + (f"_by_{second}" if second else ""), f"Predicted {OUTPUT_BY_KEY[o].name} against {charts.short(key)}", _explain(base, second, show, scaps, beyond, band is not None), table)
    ui.panels(outputs, panel)


def _explain(base, second, show, scaps, beyond, band):
    text = ("**Line:** the average prediction of representative candidates (partial dependence). Each candidate keeps its own other inputs while this one moves through your range; PCE is rebuilt for every candidate before averaging. "
            if base is None else "**Line:** the prediction for one configuration in which only this input changes (one-at-a-time sensitivity). ")
    if second:
        text += "**Each line style:** another value of the second input, evenly spaced between 10 and 90% of its range. " + ("This is a slice through the two-input partial dependence. " if base is None else "")
    elif band:
        text += "**Shaded band:** the middle 80% of the candidates. This is the variety of your study, not a confidence interval. "
    elif base is None and show != SHOW[0]:
        text += "**Thin lines:** 30 single candidates, chosen evenly from the worst to the best (individual conditional expectation). Lines that cross or turn differently show interactions. "
    if show == SHOW[3]:
        text += "All lines start at zero, so only the change is visible. "
    text += "**Yellow point:** highest point of a line. "
    if scaps is not None and len(scaps):
        text += "**Diamonds:** existing SCAPS results with exactly these inputs. "
    return text + ("**Orange background:** beyond the trained range. Points without a supported prediction are left out." if beyond else "")


def _scaps(curves, second, base, key, o, convert):
    """Existing SCAPS results that match a curve in all other inputs. Only possible if the other inputs are fixed."""
    if base is None:
        return None
    found = []
    for n, r in curves.items():
        hits = reference.matches(r.base.iloc[0].to_dict(), key)
        if hits is not None and len(hits):
            found.append(pd.DataFrame({"x": convert(hits[key]), "Value": hits[o].astype(float), "Series": n, "Simulation_ID": hits.Simulation_ID}))
    return pd.concat(found) if found else pd.DataFrame(columns=["x", "Value", "Series", "Simulation_ID"])


def _report(run, key, name, curves, outputs, second, base, u):
    """Numbers and sentences below the chart."""
    main = REBUILT if REBUILT in outputs else outputs[0]
    notes = []
    for n, r in curves.items():
        for o in (outputs if not second else [main]):
            t = r.table(o)
            notes.append((f"{charts.short(second)} {n}. " if second else "") + findings.curve(key, u[key], t.x, t.Mean, o, "The average" if base is None else "The prediction"))
    notes += list(dict.fromkeys(filter(None, (findings.population(r) for r in curves.values()))))
    if base is not None:
        hits = reference.matches(next(iter(curves.values())).base.iloc[0].to_dict(), key)
        notes.append("No existing SCAPS result matches this configuration exactly, so the curve shows the trained model only." if hits is None or not len(hits) else f"{len(hits)} existing SCAPS results match the first curve exactly and are drawn as diamonds.")
    if base is None and not second:
        r = curves[next(iter(curves))]
        y = r.Y[main]
        rising = np.nanmean((y[:, -1] - y[:, 0])[np.isfinite(y[:, -1] - y[:, 0])] > 0) if np.isfinite(y[:, -1] - y[:, 0]).any() else np.nan
        if 0.1 < rising < 0.9:
            notes.append(f"The candidates disagree: {OUTPUT_BY_KEY[main].symbol} ends higher for {rising:.0%} of them and lower for the others, so the average hides opposite effects. Compare at different values of a second input to see why.")
    ui.observations(notes)
    if second:
        _optima(run, key, curves, main, second, u)
    if name != "selenium":
        ui.reading(findings.READING[key])


def _optima(run, key, curves, o, second, u):
    body = []
    for n, r in curves.items():
        t = r.table(o)
        best = findings.best_point(key, u[key], t.x, t.Mean, o)
        if best is None:
            body.append(([n, "no supported point", *[""] * 6], ""))
            continue
        i = int(np.nanargmax(t.Mean))
        body.append(([n, best["where"], *(out_text(r.table(q.key).Mean[i], q) for q in TARGETS), best["region"], best["place"]], ""))
    st.markdown(f"**Which {charts.short(key).lower()} is best at each {charts.short(second).lower()}?**")
    ui.html_table([charts.short(second), f"Best {charts.short(key).lower()}", *(f"{q.symbol} ({q.unit})" for q in TARGETS), f"Within {analysis.NEAR_OPTIMUM:g}% of the maximum", "Position"], body, "results")
    st.caption(f"Highest predicted {OUTPUT_BY_KEY[o].symbol} on a grid of {analysis.CURVE_POINTS} points. A wide region means that the exact value matters little.")
    names = list(curves)
    a, b = curves[names[0]].table(o), curves[names[-1]].table(o)
    found = analysis.crossings(a.x, a.Mean, b.Mean, BY_KEY[key].log, OUTPUT_BY_KEY[o].typical_error)
    if found:
        st.markdown("**Order of the curves**\n" + "\n".join("- " + findings.crossing(key, u[key], c, f"{charts.short(second)} {names[0]}", f"{charts.short(second)} {names[-1]}", o) for c in found))


def points(run, key, name, curves, second, base, label, u):
    """A point of a curve as a real configuration. An average has no single configuration, so a contributing one is offered instead."""
    box = st.expander("Inspect and export a point of a curve", on_change="rerun", key=ui.key(run, f"{name}_point_{key}"))
    if not box.open:
        return
    with box:
        names = list(curves)
        which = ui.choose(run, charts.short(second), names, f"{name}_level_{second}") if second else names[0]
        r = curves.get(which) or curves[names[0]]
        valid = [int(i) for i in np.flatnonzero(r.valid > 0)]
        if not valid:
            st.info("This curve has no supported point.")
            return
        i = st.select_slider(BY_KEY[key].name, valid, value=valid[len(valid) // 2], format_func=lambda j: findings.value_text(key, r.x[j], u[key]), key=ui.key(run, f"{name}_x_{key}_{len(valid)}"))
        row, kind = 0, "Response curve"
        if base is None:
            y = r.Y[REBUILT][:, i]
            good = np.flatnonzero(np.isfinite(y))
            options = {"Closest to the average": good[np.abs(y[good] - r.table(REBUILT).Mean[i]).argmin()], "Highest PCE": good[y[good].argmax()], "Lowest PCE": good[y[good].argmin()]}
            st.caption(f"This point of the average stands for {len(good)} configurations, so it is not one cell. Choose one of them.")
            row = int(options[ui.switch(run, "Configuration behind the average", list(options), f"{name}_member")])
            kind = "Configuration behind an average curve"
        x = analysis.space_of(run).replace(r.base.iloc[[row]].reset_index(drop=True), key, [r.x[i]], r.held).iloc[0]
        title = f"{charts.short(key)} {findings.value_text(key, r.x[i], u[key])}" + (f", {charts.short(second).lower()} {which}" if second else "")
        inspector.show(from_inputs(x, title, kind + ("" if base is None else f", held: {label}"), run), run.model, u, ui.key(run, f"{name}_show"))
