"""Results, influence: how the effect of one input depends on a second one. As predicted performance (default) or as SHAP contributions."""
import streamlit as st

from components import response, ui
from src import analysis, charts, findings
from src import influence as inf
from src.formatting import output_with_unit
from src.parameters import BY_KEY, DIRECT, OUTPUT_BY_KEY, REBUILT

PHYSICAL, SHAP = "Physical Response — Recommended", "SHAP Dependence — Advanced"
LEVELS = ("Low", "Medium", "High")


def dependence(run, output):
    """output: the one chosen at the top of the page. This section starts with it and can show another one."""
    st.subheader("How does the effect of one input depend on a second one?", anchor=False)
    view = ui.switch(run, "Display", [PHYSICAL, SHAP], "dependence_view")
    chosen = ui.pick_output(run, f"dependence_output_{output}", default=OUTPUT_BY_KEY[output].symbol)[0]
    (_physical if view == PHYSICAL else _shap)(run, chosen)


def _pick(run, output, labels, nothing):
    """Two inputs with a range, at first the two most important ones. The choice stays when the view or the output changes."""
    order = list(inf.explain(run).importance(output).Input)
    keys = [k for k in run.settings.variable if k in order]
    a, b = st.columns(2)
    with a:
        key = ui.choose(run, labels[0], keys, "dependence_input", form=charts.short, index=keys.index(order[0]))
    others = [None, *(k for k in keys if k != key)]
    with b:
        return key, ui.choose(run, labels[1], others, "dependence_second", form=lambda k: nothing if k is None else charts.short(k), index=others.index(next((k for k in order if k != key), None)))


# --- predicted performance ----------------------------------------------------------------------------------------------------------------------------

def _physical(run, output):
    st.markdown("The performance that the model predicts for your inputs, in its own unit. One input moves along the axis, the second one is held at a low, a medium and a high value.")
    key, second = _pick(run, output, ("Primary input (changes)", "Conditioning input (held at three values)"), "None: one average curve")
    o, u = run.settings.efficiency if output == REBUILT else output, ui.units(run)
    try:
        with st.skeleton(height=420):
            values, curves = analysis.conditional(run, key, second)
            held = [findings.value_text(second, v, u[second]) for v in values] if second else ["Average"]
            places = [LEVELS[analysis.conditions(run, second).index(v)] for v in values] if second else []
            names = [f"{p}: {h}" for p, h in zip(places, held)] or held
            st.markdown(f"**Average predicted {OUTPUT_BY_KEY[o].symbol} against {charts.short(key).lower()}" + (f" at three values of {charts.short(second).lower()}**" if second else "**"))
            response.draw(run, key, "conditional", dict(zip(names, curves)), [o], second, None, response.SHOW[0], u, dict(zip((f"{p}: {h}" for p, h in zip(places, held)), (charts.CONDITIONS[LEVELS.index(p)] for p in places))))
    except analysis.Unavailable as reason:
        st.info(str(reason))
        return
    e = analysis.effects(curves, o, BY_KEY[key].log)
    if e is None:
        st.info("The three curves share fewer than three supported points, so they cannot be compared in numbers. Choose another pair or narrower ranges.")
    else:
        _numbers(run, key, second, o, e, held, names, u)
    n, out = len(curves[0].base), curves[0].left_out
    st.caption(f"Method: partial dependence. Each point is the average prediction of {n} candidates of this study, the same ones in every condition. Only {charts.short(key).lower()}" + (f" and {charts.short(second).lower()} are" if second else " is") + " set; all other inputs keep their own values"
               + (", and the band gap moves with the selenium content" if "Se_x" in (key, second) and "Eg_eV" in run.settings.variable and "Eg_eV" not in (key, second) else "") + ". "
               + (f"{out} of {n + out} reference candidates are left out because they fail a physical check somewhere, mostly where the current falls to zero. " if out else "")
               + "".join(f"{x} " for x in dict.fromkeys(findings.population(r) for r in curves if r.population_changes))
               + ("PCE is predicted directly, as you selected. " if o == DIRECT else "PCE is rebuilt from Voc × Jsc × FF for every candidate. " if o == REBUILT else "")
               + f"{sum(r.predictions for r in curves):,} extra predictions. An average is not one cell, and a prediction is no proof of a physical cause. To hold one complete configuration instead, use Response.")
    ui.reading(findings.READING[key])
    response.points(run, key, "conditional", dict(zip(names, curves)), second, None, None, u)


def _numbers(run, key, second, o, e, held, names, u):
    """Reading, table and bars below the curves. All three show the same numbers."""
    out, t = OUTPUT_BY_KEY[o], e.table
    headline, notes = findings.conditional(key, u[key], second, held, e, o)
    if headline:
        st.markdown(f"**{headline}**")
    ui.observations(notes)
    a, b = (findings.value_text(key, x, u[key]) for x in e.interval)
    first, last = f"{out.symbol} at minimum ({a})", f"{out.symbol} at maximum ({b})"
    changes = [findings.amount(o, v, True) for v in t.Change]
    changes_too = [c + (f" ({v:+.0f}%)" if v == v else "") for c, v in zip(changes, t.Percent)]
    course = [findings.course(key, u[key], r, q, o) for r, q in zip(t.itertuples(), e.turns)]
    label = charts.short(second) if second else "Curve"
    ui.html_table([label, first, last, "Change", "Full span", "Course of the curve"],
                  [([n, output_with_unit(r.Start, out), output_with_unit(r.End, out), (c, "changed"), findings.amount(o, r.Span), w], "") for n, r, c, w in zip(names, t.itertuples(), changes_too, course)], "results calc")
    st.caption(f"Minimum and maximum: of the {charts.short(key).lower()}. Full span: from the lowest to the highest point of the curve. It is larger than the change if the curve turns.")
    if not second:
        return
    factor, unit = (1000, "mV") if out.unit == "V" else (1, out.error_unit)
    bars = t.assign(Name=names, Low=(t.Lowest - t.Start) * factor, High=(t.Highest - t.Start) * factor, Text=changes)
    ui.figure(charts.effect_bars(bars.assign(Change=t.Change * factor), f"Change of {out.symbol} ({unit}) from {findings.value_range(key, *e.interval, u[key])}"), f"conditional_change_{key}_{o}_by_{second}", f"Change of predicted {out.name} over the range of {charts.short(key)} in each condition",
              f"**Bar and number:** {out.symbol} at the highest minus {out.symbol} at the lowest {charts.short(key).lower()}. **Thin dark line:** everything the curve passes through, measured from its start. If the line is longer than the bar, the curve turns on its way.",
              t.assign(Condition=names, Unit=out.unit).rename(columns={"Percent": "Change_percent"}))


# --- SHAP contributions -------------------------------------------------------------------------------------------------------------------------------

def _shap(run, output):
    o, u, e = OUTPUT_BY_KEY[output], ui.units(run), inf.explain(run)
    st.markdown(f"**How does the contribution depend on the value of one input?**  \nA SHAP value is the part of a prediction that is credited to one input, measured from the average of your study. Zero means no change from the average. It is not a predicted {o.symbol}.")
    k, c = _pick(run, output, ("Input", "Colour by"), "No colour")
    t = e.table(output)
    q = t[t.Input == k].reset_index(drop=True)
    if c:
        q["Other"] = BY_KEY[c].from_model(e.X[c].to_numpy(), u[c])
    ui.figure(charts.dependence(q, k, u[k], output, c, u.get(c)), f"shap_{output}_{k}", f"SHAP value of {charts.short(k)} against its value",
              "One dot for each candidate. Vertical spread at the same input value means that other inputs change the effect. If the colours are ordered in this spread, the second input is one of them.", q)
    _groups(run, output, k, c, u)
    if output == REBUILT and run.settings.efficiency == DIRECT:
        st.caption("SHAP values describe the rebuilt PCE, also in a study that ranks by the directly predicted PCE.")


def _groups(run, output, k, c, u):
    o, t = OUTPUT_BY_KEY[output], inf.grouped(run, output, k, c)
    between = lambda key, a, b: findings.value_range(key, a, b, u[key])
    t["Name"] = [f"{LEVELS[g]}: {between(k, a, b)}" for g, a, b in zip(t.Group, t.From, t.To)]
    t["Level"] = [f"{LEVELS[g]}: {between(c, a, b)}" for g, a, b in zip(t.Second_group, t.Second_from, t.Second_to)] if c else "All candidates"
    groups, levels = list(dict.fromkeys(t.Name)), list(dict.fromkeys(t.Level))
    st.markdown("**The same contributions, averaged in groups**")
    ui.figure(charts.grouped(t, groups, charts.short(k), charts.short(c) if c else None, output, inf.FEW), f"shap_groups_{output}_{k}" + (f"_by_{c}" if c else ""), f"Mean SHAP value of {charts.short(k)} in groups",
              "The range of each input is divided into thirds on its own scale. Each point is the mean SHAP value of the candidates in a group. Lines with different slopes mean that the second input changes the effect. "
              f"**Open points:** fewer than {inf.FEW} candidates, so the mean is uncertain.", t)
    cell = lambda r: "no candidate" if not r.Candidates else f"{r.Mean:+.{o.decimals}f} (median {r.Median:+.{o.decimals}f}, n = {r.Candidates})"
    ui.html_table([charts.short(k), *(f"{charts.short(c)}, {x[0].lower() + x[1:]}" if c else x for x in levels)], [([g, *(cell(r) for r in t[t.Name == g].itertuples())], "") for g in groups], "results")
    st.caption(f"Mean SHAP value in {o.error_unit}, with the median and the number of candidates. The groups share {t.Candidates.sum()} candidates, so small differences between them can be chance.")
