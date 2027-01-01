"""Results: which inputs matter in this study, overall and for one configuration."""
import numpy as np
import streamlit as st

from components import inspector, ui
from src import analysis, charts, reference
from src import influence as inf
from src.configuration import from_inputs
from src.formatting import number
from src.parameters import OUTPUT_BY_KEY, TARGETS

VIEWS = ["Whole study", "Direction (SHAP)", "One configuration", "Research project"]


def influence(run):
    st.header("Which inputs decide the result?", anchor=False)
    with st.container(horizontal=True, gap="large"):
        view = ui.switch(run, "View", VIEWS, "influence_view")
        output = ui.pick_output(run, "influence_output")[0]
    if len(run.settings.variable) < 2 and view in VIEWS[:1]:
        st.info("Only one input has a range, so all of the variation comes from it. Its curve is under Response.")
        return
    cut = analysis.narrowed(run)
    if cut and view != VIEWS[3]:
        st.info(f"Calculated inside the supported part of your ranges. Cut: {', '.join(charts.short(k).lower() for k in cut)}.")
    {VIEWS[0]: _shares, VIEWS[1]: _shap, VIEWS[2]: _local, VIEWS[3]: _research}[view](run, output)


def _shares(run, output):
    o = OUTPUT_BY_KEY[output]
    with st.skeleton(height=380):
        shares = inf.variance_shares(run)
        t = inf.variance_table(shares, output)
        st.markdown(f"**Share of the variation of {o.symbol} that each input causes inside your ranges**")
        ui.figure(charts.influence_bars(t), f"influence_{output}", f"Share of the variance of {o.name} caused by each input",
                  "**Bar:** everything that disappears if this input is known, including its interactions (total index). **Dark tick:** the part it causes alone (first-order index). A wide gap between tick and bar end means that the input "
                  "acts together with others. **Thin line:** 90% range of the calculation. Bars can add up to more than 100% because an interaction counts for both inputs.\n\n"
                  f"Variance-based (Sobol) indices of the trained model: {shares['evaluations']:,} extra predictions on a Saltelli design, no new SCAPS simulation.", t)
    top, weak = t.iloc[0], t[t.Total < 1]
    joint = t.assign(Gap=t.Total - t.First).sort_values("Gap", ascending=False).iloc[0]
    ui.observations([f"{charts.short(top.Input)} matters most: {top.Total:.0f}% of the variation of {o.symbol} involves it.",
                     f"{charts.short(joint.Input)} acts largely together with other inputs: {joint.Total:.0f}% with them, {max(joint.First, 0):.0f}% alone." if joint.Gap > 5 else None,
                     f"Below 1%: {', '.join(charts.short(k).lower() for k in weak.Input)}." if len(weak) else None])
    st.caption("Importance depends on your ranges: an input with a narrow range, or a fixed one, cannot matter much here. Importance is not proof of a physical cause.")


def _shap(run, output):
    o = OUTPUT_BY_KEY[output]
    with st.skeleton(height=460):
        e = inf.explain(run)
        order, t = e.importance(output), e.table(output)
        st.markdown(f"**In which direction does each input move {o.symbol}?**")
        ui.figure(charts.beeswarm(t, list(order.Input), output, ui.units(run)), f"shap_{output}", f"SHAP values of {o.name} for {len(e.X)} candidates",
                  f"Each dot is one of {len(e.X)} candidates. Its position is the change of the predicted {o.symbol} that this input causes, compared with the average of the study, in {o.error_unit}. "
                  "Yellow: the input is low in your range, dark blue: high. Dark dots on the right mean that high values help. Inputs are sorted by their mean absolute value.\n\n"
                  f"Approximation: {e.paths} random paths for each candidate, background of {e.background} candidates of this study, {e.evaluations:,} extra predictions. "
                  + ("PCE is explained directly, as one function of the 12 inputs. It is not combined from the values of Voc, Jsc and FF." if output == TARGETS[3].key else ""), t)
    steady = []
    for k in order.Input[:3]:
        q = t[t.Input == k]
        r = np.corrcoef(q.Position, q.SHAP)[0, 1]
        size = order.set_index("Input").loc[k].iloc[0]
        steady.append(f"{charts.short(k)}: changes {o.symbol} by {size:.{o.decimals}f} {o.error_unit} on average, " + ("high values help." if r > 0.5 else "high values hurt." if r < -0.5 else "without one steady direction."))
    ui.observations(steady)
    st.markdown("**How does the contribution depend on the value of one input?**")
    a, b = st.columns(2)
    with a:
        k = ui.choose(run, "Input", list(order.Input), "dependence_input", form=charts.short)
    others = [None, *(q for q in order.Input if q != k)]
    with b:
        c = ui.choose(run, "Colour by", others, "dependence_color", form=lambda q: "No colour" if q is None else charts.short(q), index=min(1, len(others) - 1))
    q = t[t.Input == k].reset_index(drop=True)
    u = ui.units(run)
    if c:
        from src.parameters import BY_KEY
        q["Other"] = BY_KEY[c].from_model(e.X[c].to_numpy(), u[c])
    ui.figure(charts.dependence(q, k, u[k], output, c, u.get(c)), f"shap_{output}_{k}", f"SHAP value of {charts.short(k)} against its value",
              "One dot for each candidate. Vertical spread at the same input value means that other inputs change the effect. If the colours are ordered in this spread, the second input is one of them.", q)


def _local(run, output):
    o = OUTPUT_BY_KEY[output]
    st.markdown(f"**Why does one configuration get its predicted {o.symbol}?**")
    label, X = ui.pick_reference(run, "local_reference", "Configuration")
    try:
        with st.skeleton(height=420):
            e = inf.explain(run, X)
            j = inf.TARGET_KEYS.index(output)
            values = e.values[0, :, j]
            names = [f"{charts.short(k)} = {_shown(run, k, X[k].iloc[0])}" for k in e.inputs]
            ui.figure(charts.waterfall(names, values, e.base[0, j], e.prediction[0, j], output), f"explanation_{output}", f"Contribution of each input to predicted {o.name} of one configuration",
                      f"From the average of the study at the top to this configuration at the bottom. Each bar is the contribution of one input; together they give exactly the difference. Estimated with {e.paths} random paths, "
                      f"largest standard error {e.error[0, :, j].max():.{o.decimals + 1}f} {o.error_unit}.", e.table(output))
    except ValueError as reason:
        st.info(str(reason))
        return
    order = np.argsort(-np.abs(values))
    ui.observations([f"{names[i]} {'raises' if values[i] > 0 else 'lowers'} {o.symbol} by {abs(values[i]):.{o.decimals}f} {o.error_unit}." for i in order[:3]])
    st.caption("A contribution compares with the average of your study. It is not the change you get by altering one input alone; for that, see Response.")
    inspector.inspect(run, run.model, {label: from_inputs(X.iloc[0], label, "Local explanation", run)}, f"local_{run.id}")


def _shown(run, k, v):
    from src.formatting import with_unit
    from src.parameters import BY_KEY
    u = run.settings.unit(k)
    return with_unit(BY_KEY[k].from_model(v, u), u, 3)


def _research(run, output):
    table = reference.research_importance()
    if table is None:
        st.info("The file with the results of the research project is missing.")
        return
    symbol = OUTPUT_BY_KEY[output].symbol
    st.markdown(f"**Importance for {symbol} over the complete training range, as published in the research report**")
    st.markdown("These numbers belong to the original 2,041 training simulations, not to your study. They were calculated against SCAPS, for the directly predicted outputs.")
    for column, measure in zip(st.columns(2, gap="large"), table.Measure.unique()):
        q = table[(table.Output == symbol) & (table.Measure == measure)].drop(columns=["Output", "Measure"]).T.iloc[:, 0].astype(float).sort_values(ascending=False)
        t = q.rename("Value").reset_index(names="Input")
        t["Name"] = [charts.short("Eg_eV" if k == "dEg_total_eV" else k) for k in t.Input]
        with column:
            title = "Permutation share (%)" if measure.startswith("Perm") else f"Mean absolute SHAP ({OUTPUT_BY_KEY[output].error_unit})"
            ui.figure(charts.simple_bars(t, "Name", "Value", title, charts.BLUE), f"research_{symbol}_{'permutation' if measure.startswith('Perm') else 'shap'}", f"{measure} for {symbol} in the research project",
                      "Permutation: how much worse the model agrees with SCAPS when this input is shuffled, as a share of all inputs. SHAP: the average size of the contribution. "
                      "The band gap is its deviation from the value that belongs to the composition.", t[["Name", "Value"]])
    first = t.Name.iloc[0]
    ui.observations([f"In the whole training range, {first.lower()} has the largest mean absolute SHAP value for {symbol}, {number(t.Value.iloc[0], 3)} {OUTPUT_BY_KEY[output].error_unit}."])
