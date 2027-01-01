"""Results: selenium content and the three films of the research project."""
import numpy as np
import pandas as pd
import streamlit as st

from components import inspector, response, ui
from src import analysis, charts, films, findings, reference
from src.configuration import from_inputs
from src.formatting import output as out_text
from src.parameters import BY_KEY, OUTPUT_BY_KEY, REBUILT, TARGETS

SERIES, CENTRE = "Conditions of the SCAPS series", "Centre of your ranges"
ONE, ALL = "One condition", "All conditions of your study"


def materials(run):
    has_se = "Se_x" in run.settings.variable
    view = ui.switch(run, "Question", ["Three films", "Selenium content"], "material_view")
    if view == "Three films":
        _films(run)
    elif has_se:
        _selenium(run)
    else:
        st.info("The selenium content is fixed in this study, so its effect cannot be shown. Give it a range in step 1.")


def _selenium(run):
    st.header("What does the selenium content change?", anchor=False)
    st.markdown("In these simulations selenium sets the band gap, the electron affinity, the permittivity and the absorption edge. **Lifetime, doping and mobility are independent inputs here.** "
                "The real cell may gain lifetime from selenium, but the data contain no such relation, so no conclusion about defect passivation is possible.")
    response.one_input(run, "Se_x", "selenium", compare="Lifetime_ns")
    pairs = [("Se_x", k) for k in ("Thickness_um", "Lifetime_ns") if k in run.settings.variable]
    if pairs:
        with st.container(horizontal=True):
            for q in pairs:
                st.button(f"Map: selenium × {charts.short(q[1]).lower()}", key=ui.key(run, f"go_{q[1]}"), on_click=_open_map, args=(run, q), icon=":material/grid_on:")
    with st.expander("Why there is no scenario that links selenium and lifetime"):
        st.markdown("The literature discusses that selenium passivates defects and so lengthens the lifetime. The files of this project contain no numerical relation that could be used for these films, and their lifetime was never measured. "
                    "A made-up relation would decide the answer by itself. To test your own assumption, compare the curves at different lifetimes above, or enter two configurations in Single Prediction.")


def _open_map(run, pair):
    from components.results import SECTION
    st.session_state[ui.key(run, SECTION)] = "Interactions"
    st.session_state.wanted_pair = pair


def _conditions(run, label, key):
    """{film name: electrical conditions}"""
    if label == SERIES:
        return {f.name: films.scaps_condition(f) for f in films.FILMS}
    x = analysis.centre(run).iloc[0].to_dict() if label == CENTRE else ui.references(run)[label].iloc[0].to_dict()
    return {f.name: {k: float(x[k]) for k in films.ELECTRICAL} for f in films.FILMS}


def _films(run):
    st.header("Which of the three films is the best, and when does the order change?", anchor=False)
    st.markdown("Selenium content, thickness and optical band gap were measured. Lifetime, doping, mobility and the contacts were **not**. So the films are compared under the same assumed electrical conditions, "
                "and no film is the best in general.")
    with st.expander("The films and what is uncertain about them"):
        ui.html_table(["Film", "Se fraction", "Thickness (nm)", "Band gap from composition (eV)", "Reported optical gap (eV)"],
                      [([f.name, f"{f.se:g}", f"{f.thickness_um * 1000:.0f}", f"{films.gap_of(f):.3f}", f"{f.optical_gap:.2f}"], "") for f in films.FILMS])
        st.markdown("\n".join(f"- **{f.name}:** {f.note}" for f in films.FILMS) + "\n\nThe optical gap was read from transmittance. The gap from the composition is the one in the SCAPS models behind the training data.")
    mode = ui.switch(run, "Conditions", [ONE, ALL], "film_mode", help="One condition: lifetime, doping and the other inputs have one value, equal for all films. All conditions: the electrical conditions of your candidates, the same set for every film.")
    reported = st.checkbox("Use the reported optical band gaps instead of the gaps from the composition", key=ui.key(run, "film_gap"), persist_state="session")
    try:
        if mode == ALL:
            _paired(run, reported)
        _sweep(run, mode, reported)
    except analysis.Unavailable as reason:
        st.info(str(reason))


def _paired(run, reported):
    c = films.compare(run, reported=reported)
    output = ui.pick_output(run, "film_pair_output")[0]
    o = OUTPUT_BY_KEY[output]
    t, pairs = c.table(output), c.pairs(output, o.typical_error)
    st.markdown(f"**How often is each film the best in {o.symbol}, over {len(c.conditions)} conditions of your study?**")
    share = t[["Film", "Best in (%)"]].rename(columns={"Best in (%)": "Share"})
    ui.figure(charts.shares(share), f"films_best_{output}", f"Share of conditions in which each film has the highest {o.name}",
              "Every film meets the same electrical conditions, taken from the candidates of your study. The shares depend on your ranges, which are assumptions. They are not probabilities for the real films.", t)
    points = pd.concat([pd.DataFrame({"Film": n, "Value": y[output]}) for n, y in c.Y.items()])
    ui.figure(charts.film_boxes(points, output), f"films_spread_{output}", f"Spread of predicted {o.name} of the three films", "Box: middle half of the conditions. White line: median. Whiskers: lowest and highest value.", points)
    number = lambda v: f"{v:.{o.decimals}f}"
    ui.html_table(["Film", f"Mean ({o.unit})", "Median", "10th to 90th percentile", "Best in"], [([r.Film, number(r.Mean), number(r.Median), f"{number(r.P10)} to {number(r.P90)}", f"{r._5:.0f}%"], "") for r in t.itertuples(index=False)])
    st.markdown("**Two films under the same condition**")
    ui.html_table(["Pair", f"Mean difference ({o.error_unit})", "10th to 90th percentile", "First ahead", "Second ahead", f"Closer than {o.typical_error:g}"],
                  [([r[0], f"{r[1]:+.{o.decimals}f}", f"{r[2]:+.{o.decimals}f} to {r[3]:+.{o.decimals}f}", f"{r[4]:.0f}%", f"{r[5]:.0f}%", f"{r[6]:.0f}%"], "") for r in pairs.itertuples(index=False)])
    top = t.sort_values("Best in (%)", ascending=False).iloc[0]
    ui.observations([f"{top.Film} leads in {top['Best in (%)']:.0f}% of the conditions. " + ("The order is not stable: another film leads in many conditions." if top["Best in (%)"] < 80 else "The order is fairly stable in your ranges."),
                     f"{c.left_out} conditions were left out because the prediction of at least one film was not supported or not plausible." if c.left_out else None])


def _grid(run, key):
    """The range of the study; for a fixed input the trained range, which is said on the page."""
    lo, hi = run.settings.ranges()[key]
    if lo < hi:
        return analysis.grid(run, key), False
    p = BY_KEY[key]
    return (np.geomspace(p.low, p.high, analysis.CURVE_POINTS) if p.log else np.linspace(p.low, p.high, analysis.CURVE_POINTS)), True


def _sweep(run, mode, reported):
    st.subheader("When does the order change?", anchor=False)
    a, b = st.columns(2, vertical_alignment="bottom")
    with a:
        key = ui.choose(run, "Input that changes", films.SWEEPS, "film_sweep", form=charts.short)
    u, second, label, conditions = ui.units(run), None, None, None
    x, outside_study = _grid(run, key)
    if mode == ONE:
        with b:
            label = ui.choose(run, "Electrical conditions", [SERIES, CENTRE, *[n for n in ui.references(run) if "candidate" in n]], "film_conditions")
        conditions = _conditions(run, label, key)
        second = ui.choose(run, "Compare at different values of", [None, *[k for k in films.SWEEPS if k != key]], "film_second", form=lambda k: "No comparison" if k is None else charts.short(k))
        shown = {k: v for k, v in conditions["C-103"].items() if k not in (key, second)}
        st.caption("Held for all films: " + ", ".join(f"{charts.short(k).lower()} {findings.value_text(k, v, u[k])}" for k, v in shown.items() if k != "CBO_eV" or label != SERIES) + "."
                   + (" The band offset follows from the composition, as in the SCAPS series." if label == SERIES and "CBO_eV" in shown else ""))
    if outside_study:
        st.caption(f"{charts.short(key)} is fixed in your study. Here it moves through its trained range, for this comparison only.")
    visible = st.pills("Films", list(charts.FILM_COLORS), selection_mode="multi", default=list(charts.FILM_COLORS), key=ui.key(run, "film_visible"), persist_state="session") or list(charts.FILM_COLORS)
    outputs = ui.pick_output(run, "film_output", every=True)
    convert = lambda v: BY_KEY[key].from_model(np.asarray(v, float), u[key])
    with st.skeleton(height=560):
        values = [None]
        if second:
            grid, _ = _grid(run, second)
            values = [float(grid[i]) for i in (len(grid) // 10, len(grid) // 2, len(grid) - 1 - len(grid) // 10)]
        names = [findings.value_text(second, v, u[second]) for v in values] if second else [""]
        sweeps = {n: films.sweep(run, key, x, {f: {**c, **({second: v} if second else {})} for f, c in conditions.items()} if conditions else None, reported) for n, v in zip(names, values)}

        def draw(o, height):
            lines = pd.concat([pd.DataFrame({"x": convert(r.x), "Value": r.table(o).Mean, "Series": f, "Level": n}) for n, s in sweeps.items() for f, r in s.items() if f in visible])
            points = []
            for n, s in sweeps.items():
                for f, r in s.items():
                    hits = reference.matches(r.base.iloc[0].to_dict(), key) if conditions and f in visible else None
                    if hits is not None and len(hits):
                        points.append(pd.DataFrame({"x": convert(hits[key]), "Value": hits[o].astype(float), "Series": f, "Simulation_ID": hits.Simulation_ID}))
            points = pd.concat(points) if points else pd.DataFrame(columns=["x", "Value", "Series", "Simulation_ID"])
            points = points[points.x.between(convert(x)[0] * 0.999999, convert(x)[-1] * 1.000001)] if len(points) and x[0] > 0 else points
            ui.figure(charts.curves(lines.dropna(subset="Value"), o, key, u[key], scaps=points, levels=names if second else None, level_title=charts.short(second) if second else None, colors=charts.FILM_COLORS, height=height),
                      f"films_{key}_{o}" + (f"_by_{second}" if second else ""), f"Predicted {OUTPUT_BY_KEY[o].name} of the three films against {charts.short(key)}",
                      ("Each line is one film with the same electrical conditions. " if conditions else "Each line is the average of one film over the electrical conditions of your study, the same conditions for every film. ")
                      + "Colour: film. " + ("Line style: value of the second input. " if second else "") + ("**Diamonds:** existing SCAPS results with exactly these inputs." if len(points) else "No existing SCAPS result matches these conditions exactly, so only the trained model is shown."), lines)
        ui.panels(outputs, draw)
    main = REBUILT if REBUILT in outputs else outputs[0]
    crossing_configs = _order(run, sweeps, key, main, second, conditions, reported, u)
    if conditions:
        _explain_difference(run, key, conditions, x, reported, u, crossing_configs)
    ui.reading("The films differ in thickness more than in composition. A thin film suffers less when carriers are short-lived; a thick film absorbs more light when they live long.")


def _order(run, sweeps, key, o, second, conditions, reported, u):
    """Who leads where, and the configurations at the crossovers."""
    out, lines, body, configs = OUTPUT_BY_KEY[o], [], [], {}
    for n, s in sweeps.items():
        tables = {f: r.table(o).Mean.to_numpy() for f, r in s.items()}
        x = next(iter(s.values())).x
        V = np.column_stack(list(tables.values()))
        good = np.flatnonzero(np.isfinite(V).all(1))
        where = f" ({charts.short(second).lower()} {n})" if second else ""
        if not len(good):
            lines.append("No supported prediction for all three films" + where + ".")
            continue
        body += [([f + (f", {n}" if second else ""), *(f"{tables[f][i]:.{out.decimals}f}" for i in (good[0], good[len(good) // 2], good[-1]))], "") for f in tables]
        names, found = list(tables), 0
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for c in analysis.crossings(x, tables[a], tables[b], BY_KEY[key].log, out.typical_error):
                    found += 1
                    lines.append(findings.crossing(key, u[key], c, a, b, o) + (f" Here {charts.short(second).lower()} is {n}." if second else ""))
                    if conditions and not second:
                        for f in (a, b):
                            at = films.preset(films.BY_NAME[f], {**conditions[f], key: c["x"]}, reported).iloc[0]
                            configs[f"{f} at the crossover with {b if f == a else a}, {findings.value_text(key, c['x'], u[key])}"] = from_inputs(at, f"{f} at {charts.short(key).lower()} {findings.value_text(key, c['x'], u[key])}", "Film crossover", run, True)
        if not found:
            lines.append(f"The order of the films does not change{where}: {names[int(V[good[0]].argmax())]} leads over the whole range.")
    first = next(iter(sweeps.values()))
    x = next(iter(first.values())).x
    st.markdown(f"**Predicted {out.symbol} ({out.unit}) at the start, middle and end of the range**")
    ui.html_table(["Film", *(findings.value_text(key, x[i], u[key]) for i in (0, len(x) // 2, -1))], body)
    ui.observations(lines)
    st.caption(f"Crossovers are predicted by the trained model and interpolated between {len(x)} grid points. A lead below {out.typical_error:g} {out.error_unit} is not certain, because the model itself is off by that much on average.")
    return configs


def _explain_difference(run, key, conditions, x, reported, u, crossing_configs):
    st.subheader("Where does the difference between two films come from?", anchor=False)
    i = st.select_slider(BY_KEY[key].name, range(len(x)), value=len(x) // 2, format_func=lambda n: findings.value_text(key, x[n], u[key]), key=ui.key(run, f"film_at_{key}_{len(x)}"))
    at = {f: {**c, key: float(x[i])} for f, c in conditions.items()}
    values = {f: films.outputs_at(run, films.BY_NAME[f], c, reported) for f, c in at.items()}
    ui.html_table(["Film", *(f"{o.symbol} ({o.unit})" for o in TARGETS)], [([f, *(out_text(v[o.key], o) for o in TARGETS)], "") for f, v in values.items()])
    rows, lines, names = [], [], list(values)
    for n, a in enumerate(names):
        for b in names[n + 1:]:
            d = analysis.decomposition(values[a], values[b])
            if d is None:
                lines.append(f"{b} against {a}: not possible, because one predicted output is zero.")
                continue
            rows += [{"Pair": f"{b} against {a}", "Part": OUTPUT_BY_KEY[k].symbol, "Value": v} for k, v in d["parts"].items()]
            main = max(d["parts"], key=lambda k: abs(d["parts"][k]))
            lines.append(f"{b} against {a}: {d['points']:+.2f} points PCE, {d['percent']:+.1f}% relative, {d['total']:+.1f} log-percent. Largest part: {OUTPUT_BY_KEY[main].symbol} ({d['parts'][main]:+.1f}).")
    if rows:
        t = pd.DataFrame(rows)
        ui.figure(charts.stacked_steps(t), f"decomposition_{key}", "Contribution of Voc, Jsc and FF to the PCE difference of each pair of films",
                  "100·ln(PCE₂/PCE₁) is the exact sum of the same expression for Voc, Jsc and FF, because PCE is their product. Right of zero: this output favours the first-named film. "
                  "The unit is log-percent, which is close to a relative change in percent for small differences. It is not the difference in percentage points.", t)
    ui.observations(lines)
    found = {f"{f} at {findings.value_text(key, x[i], u[key])}": from_inputs(films.preset(films.BY_NAME[f], c, reported).iloc[0], f"Film {f}, {charts.short(key).lower()} {findings.value_text(key, x[i], u[key])}", "Film comparison", run) for f, c in at.items()}
    inspector.inspect(run, run.model, {**found, **crossing_configs}, f"films_{run.id}")
    st.button("Add the three films at this point to the SCAPS collection", key=ui.key(run, "add_films"), icon=":material/playlist_add:", on_click=inspector.add, args=tuple(found.values()))
