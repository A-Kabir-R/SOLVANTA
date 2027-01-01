"""Results: how certain the predictions are, and which designs stay good when unknown inputs vary."""
import pandas as pd
import streamlit as st

from components import inspector, ui
from src import analysis, charts, robust
from src.alternatives import choices
from src.configuration import from_inputs, support
from src.findings import value_text
from src.formatting import output as out_text
from src.parameters import BY_KEY, GAP, OUTPUT_BY_KEY, PARAMETERS, REBUILT, TARGETS
from src.uncertainty import DEFAULT_LEVEL, LEVELS, available, coverage, intervals
from src.validation import DOMAIN

KINDS = """- **Model against SCAPS:** how far the trained model may be from a SCAPS simulation. The intervals here describe only this.
- **Unknown inputs:** lifetime, doping or mobility of a real film. The robust designs below show this as the spread between scenarios.
- **SCAPS against reality:** simplified device physics, for example no grain boundaries and one defect level. Not quantified in this project.
- **Measurement:** errors of composition, thickness and band gap of a real film. Not part of any number here."""


def reliability(run):
    st.header("How certain are these predictions?", anchor=False)
    with st.expander("Four kinds of uncertainty that must not be mixed"):
        st.markdown(KINDS)
    _intervals(run)
    _domain(run)
    _robust(run)


def _intervals(run):
    if not available(run.model):
        st.info("**Uncertainty unavailable.** The file models/uncertainty.json is missing, so only the predictions are shown.")
        return
    a, b = st.columns(2, vertical_alignment="bottom")
    with a:
        output = ui.pick_output(run, "interval_output", default=OUTPUT_BY_KEY[REBUILT].symbol)[0]
    with b:
        level = ui.switch(run, "Interval", LEVELS, "interval_level", default=DEFAULT_LEVEL, format_func=lambda v: f"{v:.0%}")
    items, o = choices(run), OUTPUT_BY_KEY[output]
    rows = [c.row for c in items]
    X, Y = run.inputs.iloc[rows], run.outputs.iloc[rows]
    with st.skeleton(height=300):
        bounds = intervals(run.model, X, Y, level)
        distance, isolation = support(run.model)(X)
        t = pd.DataFrame({"Name": [c.brief for c in items], "Value": Y[output].to_numpy(), "Low": bounds[output][1], "High": bounds[output][2], "Standard deviation": bounds[output][0]})
        st.markdown(f"**{o.name} of the recommended candidates with {level:.0%} interval**")
        ui.figure(charts.interval_plot(t, output), f"intervals_{output}_{level:.0%}".replace("%", ""), f"Predicted {o.name} with interval for the recommended candidates",
                  "Dot: prediction. Bar: interval in which a SCAPS simulation of the same cell is expected. If two bars overlap widely, the model cannot tell which candidate is better.", t)
    ui.html_table(["Candidate", *(f"{q.symbol} ± SD ({q.unit})" for q in TARGETS), "Isolation", "Domain"],
                  [([c.title, *(f"{out_text(Y[q.key].iloc[i], q)} ± {out_text(bounds[q.key][0][i], q)}" for q in TARGETS), f"{isolation[i]:.0%}", DOMAIN[run.domain[c.row]].split(",")[0]], "") for i, c in enumerate(items)])
    st.caption("SD: standard deviation of the Gaussian Process. Isolation: share of the training simulations that lie at least as far from their neighbours as this candidate. A low value means a sparsely covered region. It is not a probability.")
    best = t.sort_values("Value", ascending=False).iloc[0]
    same = [n for n, high in zip(t.Name, t.High) if high >= best.Low and n != best.Name]
    ui.observations([f"Measured on 996 separate SCAPS cells, the {level:.0%} interval of {o.symbol} contains {100 * coverage(run.model, 'Benchmark', output, level):.0f}% of the results.",
                     f"The interval of {best.Name} overlaps with {len(same)} of the other {len(t) - 1}, so the model does not separate them with certainty." if same else None])
    with st.expander("How the intervals are calculated"):
        st.markdown(f"""The standard deviation comes from the trained Gaussian Processes: original kernels, original training inputs, no new fit. It agrees with the original scikit-learn models to eleven digits.

An interval is prediction ± q × standard deviation. The factor q is the {level:.0%} quantile of |error| / standard deviation in Group C of the SCAPS data, which was not used for training (split conformal calibration). Coverage is then measured on other data, never on Group C.

For rebuilt PCE, the three standard deviations are propagated through Voc × Jsc × FF to first order. The correlation between their errors comes from the five-fold cross-validation of the research project (between −0.09 and 0.07).

**Limit:** outside the trained ranges the intervals are too narrow. Above 3 × 10¹⁶ cm⁻³ doping, the 90% interval of rebuilt PCE contains only {100 * coverage(run.model, 'D_doping', REBUILT):.0f}% of the SCAPS results.""")


def _domain(run):
    st.subheader("Are the candidates inside the range of the training data?", anchor=False)
    n = len(run.inputs)
    counts = [int((run.domain == i).sum()) for i in range(3)]
    meaning = ("All inputs lie inside the trained ranges. This does not mean that every combination is covered equally well.",
               "Only the thickness (up to 4 µm) or only the lifetime (up to 200 ns) is beyond its range. Tested, and the errors stayed small. Recommended only if you accept it in step 2.",
               "Never tested, or tested with large errors, such as doping above 3 × 10¹⁶ cm⁻³. Never recommended.")
    ui.html_table(["Class", "Candidates", "Share", "Meaning"], [([DOMAIN[i], f"{c:,}", f"{100 * c / n:.1f}%", meaning[i]], "") for i, c in enumerate(counts)], "results words")


def _robust(run):
    st.header("Which design stays good when the unknown inputs vary?", anchor=False)
    st.markdown("You decide some inputs, for example composition and thickness. The others, such as lifetime, are uncertain. Each design is predicted under the same set of scenarios from your ranges. "
                "The ranges are assumptions, not measured probabilities.")
    variable = run.settings.variable
    if len(variable) < 2:
        st.info("This analysis needs at least two inputs with a range: one to decide and one that is uncertain.")
        return
    default = [k for k in robust.DEFAULT_DESIGN if k in variable] or [variable[0]]
    design = st.multiselect("Inputs you decide", variable, default=default[:len(variable) - 1] if len(default) == len(variable) else default, format_func=lambda k: BY_KEY[k].name, key=ui.key(run, "design_inputs"), persist_state="session")
    names = {k: v[0] for k, v in robust.CRITERIA.items()}
    offered = [k for k in names if k != "sigma" or available(run.model)]
    criteria = st.multiselect("Good means", offered, default=["mean", "p10"], format_func=names.get, key=ui.key(run, "criteria"), persist_state="session", help="Spread and model uncertainty are minimised, everything else is maximised.")
    if not criteria:
        st.info("Select at least one criterion.")
        return
    try:
        with st.skeleton(height=420):
            r = robust.evaluate(run, design, tuple(criteria))
            _designs(run, r, names)
    except analysis.Unavailable as reason:
        st.info(str(reason))


def _designs(run, r, names):
    T, u = r.table, ui.units(run)
    x, y = (r.criteria + ["mean" if r.criteria[0] != "mean" else "sd"])[:2]
    front = [int(i) for i in r.pareto]
    t = T.assign(Design=range(1, len(T) + 1), Kind=["Balanced design" if i == r.chosen else "Pareto-optimal" if i in front else "Other designs" for i in range(len(T))])
    t["Rank"] = t.Kind.map({"Other designs": 0, "Pareto-optimal": 1, "Balanced design": 2})
    st.markdown(f"**{names[y]} against {names[x][0].lower() + names[x][1:]} of {len(T)} designs, each under {len(r.scenarios)} scenarios**")
    table = pd.concat([r.designs[r.design_inputs], T], axis=1)
    ui.figure(charts.design_scatter(t, x, y, {k: f"{v[0]} ({v[1]})" for k, v in robust.CRITERIA.items()}), f"robust_{x}_{y}", f"Designs compared by {names[x]} and {names[y]}",
              "One dot for each design. Green: no other design is better in all chosen criteria. Yellow: the design whose largest shortfall is smallest, with every criterion scaled from the best (0) to the worst (1) design, without weights.", table)
    text = lambda k, i: value_text(k, r.designs[k].iloc[i], u[k])
    rows = [("Balanced design", r.chosen), ("Highest mean PCE", int(T["mean"].idxmax())), ("Highest 10th percentile", int(T["p10"].idxmax())), ("Smallest spread", int(T["sd"].idxmin()))]
    merged = {}
    for n, i in rows:
        merged.setdefault(i, []).append(n)
    ui.html_table(["Design", *(charts.short(k) for k in r.design_inputs), "Mean PCE (%)", "Median", "10th to 90th percentile", "Lowest", "Spread (SD)", "Among the best 10%"],
                  [([" and ".join([n[0], *(q[0].lower() + q[1:] for q in n[1:])]), *(text(k, i) for k in r.design_inputs), *(f"{T[c].iloc[i]:.2f}" for c in ("mean", "median")), f"{T.p10.iloc[i]:.2f} to {T.p90.iloc[i]:.2f}", f"{T.worst.iloc[i]:.2f}", f"{T.sd.iloc[i]:.2f}", f"{T.top.iloc[i]:.0f}% of scenarios"], "")
                   for i, n in merged.items()])
    best, chosen = T.loc[T["mean"].idxmax()], T.loc[r.chosen]
    ui.observations([f"The balanced design reaches {chosen['mean']:.2f}% PCE on average and at least {chosen.p10:.2f}% in nine of ten scenarios.",
                     f"Between designs the mean PCE differs by {T['mean'].max() - T['mean'].min():.2f} points, between scenarios of the same design by {T.p90.iloc[r.chosen] - T.p10.iloc[r.chosen]:.2f} points (10th to 90th percentile). "
                     + ("The unknown inputs matter more than the choice of the design." if T.p90.iloc[r.chosen] - T.p10.iloc[r.chosen] > T["mean"].max() - T["mean"].min() else "The choice of the design matters more than the unknown inputs."),
                     f"{r.left_out} scenarios were left out because at least one design was not plausible there." if r.left_out else None,
                     f"The balanced design gives up {best['mean'] - chosen['mean']:.2f} points of mean PCE for its other criteria." if best["mean"] - chosen["mean"] > 0.01 else None])
    st.caption(f"{r.predictions:,} extra predictions. Uncertain: {', '.join(charts.short(k).lower() for k in r.uncertain_inputs)}. The spread is scenario variability, not the error of the model. "
               "The lowest value is the lowest among these scenarios, not a guaranteed minimum.")
    _scenarios(run, r)


def _scenarios(run, r):
    """A design is a set of cells. Three of them, and the centre, can be inspected and exported."""
    X = pd.concat([r.designs.iloc[[r.chosen]]] * len(r.scenarios), ignore_index=True)
    X[r.uncertain_inputs] = r.scenarios[r.uncertain_inputs].to_numpy()
    if GAP in r.uncertain_inputs and "Se_x" in r.design_inputs:
        st.caption("The band gap is uncertain here, so its value follows the scenario.")
    y = run.model.predict(X[[p.key for p in PARAMETERS]])[REBUILT].to_numpy()
    order = y.argsort(kind="stable")
    picks = {"Worst scenario": order[0], "Median scenario": order[len(order) // 2], "Best scenario": order[-1]}
    st.caption("The summary of a design stands for many cells and has no single SCAPS model. These scenarios of the balanced design are real configurations.")
    found = {f"{n} of the balanced design": from_inputs(X.iloc[int(i)], f"{n}, balanced design", "Robust design", run) for n, i in picks.items()}
    inspector.inspect(run, run.model, found, f"robust_{run.id}")
