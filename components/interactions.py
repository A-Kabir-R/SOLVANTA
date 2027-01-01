"""Results: how two inputs act together. Averaged maps, maps of one configuration, and the ranking of all pairs."""
import numpy as np
import streamlit as st

from components import inspector, ui
from src import analysis, charts, films, findings
from src import influence as inf
from src.alternatives import choices
from src.configuration import from_inputs
from src.formatting import output_with_unit
from src.parameters import BY_KEY, OUTPUT_BY_KEY, REBUILT
from src.validation import IN_DOMAIN

AVERAGE, ONE = "Average over the study", "One configuration"
KINDS = {"Map": "heatmap", "Contours": "contour", "3D surface": "surface"}


def interactions(run):
    st.header("Which inputs have to be chosen together?", anchor=False)
    every = analysis.pairs(run)
    if not every:
        st.info("Two-input analysis needs at least two inputs with a range. In this study only one input varies.")
        return
    output = ui.pick_output(run, "pair_output")[0]
    if len(every) > 1:
        _ranking(run, output)
    _map(run, output, every)


def _ranking(run, output):
    o = OUTPUT_BY_KEY[output]
    with st.skeleton(height=330):
        shares = inf.interaction_shares(run)
        t = inf.pair_table(shares, output)
        top = t.head(10).copy()
        top["Pair"] = [f"{charts.short(a)} × {charts.short(b)}" for a, b in zip(top["Input 1"], top["Input 2"])]
        st.markdown(f"**Share of the variation of {o.symbol} that needs both inputs of a pair**")
        ui.figure(charts.simple_bars(top, "Pair", "Share", "Share of variance (%)", format=".2f"), f"pairs_{output}", f"Strongest interactions for {o.name}",
                  f"The {len(top)} strongest of {len(t)} pairs. The value counts all terms of the variance decomposition that contain both inputs (Liu and Owen). Zero would mean that each input has the same effect whatever "
                  f"the value of the other. {shares['evaluations']:,} extra predictions of the trained model.", t)
    a = top.iloc[0]
    ui.observations([f"The strongest interaction for {o.symbol} is {a.Pair.lower()}, with {a.Share:.1f}% of the variation ({a.Low:.1f} to {a.High:.1f}%, 90% range of the calculation)."
                     if a.Share > 0.5 else f"No pair reaches 0.5% of the variation of {o.symbol}: inside your ranges the inputs act almost independently."])


def _map(run, output, every):
    st.subheader("Map of two inputs", anchor=False)
    st.markdown("Every pair of inputs with a range is available. The pairs that the research report found important come first.")
    wanted = st.session_state.pop("wanted_pair", None)
    if wanted in every:
        st.session_state[ui.key(run, "pair")] = wanted
    pair = ui.choose(run, "Inputs", every, "pair", form=lambda q: f"{charts.short(q[0])} × {charts.short(q[1])}")
    with st.container(horizontal=True, gap="large"):
        kind = ui.switch(run, "Display", list(KINDS), "pair_kind")
        method = ui.switch(run, "Other inputs", [AVERAGE, ONE], "pair_method", help="Average: two-input partial dependence over candidates of your study. One configuration: everything else stays fixed. These are different analyses.")
    label, base = ui.pick_reference(run, "pair_reference") if method == ONE else (None, None)
    o, u, name = OUTPUT_BY_KEY[output], ui.units(run), f"map_{pair[0]}_{pair[1]}_{output}_{'average' if base is None else 'one'}"
    try:
        with st.skeleton(height=560):
            s = analysis.surface(run, pair, base)
            best = s.best(output)
            if best is None:
                st.info("No point of this map has a supported prediction.")
                return
            st.markdown(f"**Predicted {ui.small(o.name)} against {charts.short(pair[0]).lower()} and {charts.short(pair[1]).lower()}, "
                        + ("average over the study**" if base is None else f"for one configuration**  \nHeld: {label}."))
            read = _explain(s, base, kind)
            if kind == "Map":
                ui.figure(charts.heatmap(s, output, u, _points(run, s, pair, best)), name, f"Map of predicted {o.name} over two inputs", read, s.table())
            else:
                ui.plotly_figure(charts.plotly_map(s, output, u, KINDS[kind]), f"{name}_{KINDS[kind]}", f"{kind} of predicted {o.name} over two inputs", read, s.table())
    except analysis.Unavailable as reason:
        st.info(str(reason))
        return
    i, j = best
    at = " and ".join(f"{charts.short(k).lower()} {findings.value_text(k, v, u[k])}" for k, v in zip(pair, (s.x1[j], s.x2[i])))
    edge = i in (0, len(s.x2) - 1) or j in (0, len(s.x1) - 1)
    notes = [f"Highest value: {output_with_unit(s.Z[output][i, j], o)} at {at}" + (", at the edge of your ranges, so the true optimum may lie outside." if edge else "."),
             findings.joint(s.joint_share(output), charts.short(pair[0]), charts.short(pair[1]).lower(), output)]
    other = _turning(s, pair, output, u)
    missing = int((s.valid == 0).sum())
    if s.left_out:
        notes.append(f"{s.references} of {s.references + s.left_out} reference configurations are averaged, the same ones at every point. The others fail a physical check somewhere on the map.")
    if missing:
        notes.append(f"{missing} of {s.valid.size} points have no supported prediction and stay grey.")
    elif s.valid.min() < 0.95 * s.valid.max():
        notes.append(f"Between {s.valid.min()} and {s.valid.max()} configurations are valid at each point, so the average does not describe the same configurations everywhere.")
    if (s.domain > IN_DOMAIN).any() and run.settings.allow_extrapolation:
        notes.append(f"{int(((s.domain > IN_DOMAIN) & (s.valid > 0)).sum())} points are extrapolation. Do not read them as design recommendations.")
    ui.observations([*notes, other])
    st.caption(f"{s.predictions:,} extra predictions: {s.references + s.left_out} configuration{'s' if s.references > 1 else ''} × {len(s.x1)} × {len(s.x2)} grid points.")
    _inspect(run, s, pair, base, label, output, u)


def _explain(s, base, kind):
    text = (f"Each value is the average prediction of {s.references} representative candidates whose two inputs were set to this point (two-input partial dependence). It is not one cell." if base is None
            else "Each value is the prediction of one cell: the held configuration with these two inputs changed (conditional response).")
    text += {"Map": " Darker means higher. Symbols mark the highest point and the recommended candidates; only their two inputs are shown, because their other inputs differ.",
             "Contours": " Lines connect equal predictions. Close lines mean a steep change.", "3D surface": " Drag to turn. Heights and colours show the same value."}[kind]
    return text + " Grey or empty areas have no supported prediction."


def _points(run, s, pair, best):
    found = [("Highest value", s.x1[best[1]], s.x2[best[0]])]
    found += [(c.brief, *(float(run.inputs[k].iloc[c.row]) for k in pair)) for c in choices(run)[:1]]
    if set(pair) == {"Se_x", "Thickness_um"}:
        place = {"Se_x": "se", "Thickness_um": "thickness_um"}
        found += [(f"Film {f.name}", *(getattr(f, place[k]) for k in pair)) for f in films.FILMS]
    return found


def _turning(s, pair, output, u):
    """Does the best value of the first input depend on the second one?"""
    k1, k2 = pair
    rows = [(float(s.x2[i]), analysis.optimum(s.x1, s.Z[output][i], BY_KEY[k1].log)) for i in (0, len(s.x2) // 2, -1)]
    if any(b is None for _, b in rows):
        return None
    texts = [f"{findings.value_text(k1, b['x'], u[k1])} at {findings.value_text(k2, v, u[k2])}" for v, b in rows]
    same = rows[0][1]["low"] <= rows[2][1]["x"] <= rows[0][1]["high"] and rows[2][1]["low"] <= rows[0][1]["x"] <= rows[2][1]["high"]
    name = f"The best {charts.short(k1).lower()} " + ("hardly depends on " if same else "depends on ") + charts.short(k2).lower()
    return f"{name}: {', '.join(texts)}."


def _inspect(run, s, pair, base, label, output, u):
    box = st.expander("Inspect and export a point of the map", on_change="rerun", key=ui.key(run, "map_point"))
    if not box.open:
        return
    with box:
        best = s.best(REBUILT) or s.best(output)
        places = []
        for column, k, x, start in zip(st.columns(2), pair, (s.x1, s.x2), best[::-1]):
            with column:
                places.append(st.select_slider(BY_KEY[k].name, range(len(x)), value=int(start), format_func=lambda n, x=x, k=k: findings.value_text(k, x[n], u[k]), key=ui.key(run, f"map_{k}_{len(x)}_{pair}")))
        values = {k: float(x[n]) for k, x, n in zip(pair, (s.x1, s.x2), places)}
        kind = "Map of one configuration"
        if base is None:
            st.caption("This point is an average, not one cell. The configuration behind it that lies closest to the average is used.")
            base, kind = s.base, "Configuration behind an averaged map"
        space, X = analysis.space_of(run), base.reset_index(drop=True)
        for k in sorted(pair, key=lambda q: q == "Eg_eV"):
            X = space.replace(X, k, values[k])
        Y = run.model.predict(X)[REBUILT].to_numpy()
        target = s.Z[REBUILT][places[1], places[0]]
        row = int(np.abs(Y - target).argmin()) if np.isfinite(target) else 0
        title = ", ".join(f"{charts.short(k).lower()} {findings.value_text(k, v, u[k])}" for k, v in values.items())
        inspector.show(from_inputs(X.iloc[row], title[0].upper() + title[1:], kind + (f", held: {label}" if label else ""), run), run.model, u, ui.key(run, "map_show"))


