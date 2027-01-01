"""Results: how the predictions of the sampled candidates are spread and which quantities move together."""
import numpy as np
import streamlit as st

from components import inspector, ui
from src import analysis, charts
from src.alternatives import reference_row
from src.configuration import from_candidate
from src.formatting import output
from src.parameters import OUTPUT_BY_KEY, TARGETS


def candidates(run):
    st.header("How good are the designs in your ranges?", anchor=False)
    st.markdown("The spread of the predictions over all candidates that can be recommended. It shows what your ranges contain. It is not the uncertainty of a prediction and not a measured probability.")
    _distributions(run)
    _correlations(run)


def _distributions(run):
    with st.container(horizontal=True, gap="large"):
        kind = ui.switch(run, "View", ["Histogram", "Share that reaches a value"], "spread_kind")
        outputs = ui.pick_output(run, "spread_output", every=True)
    stats, chosen = analysis.statistics(run), reference_row(run)
    for pair in [outputs[i:i + 2] for i in range(0, len(outputs), 2)]:
        for column, k in zip(st.columns(len(pair), gap="large"), pair):
            v = run.outputs[k].to_numpy()[run.eligible]
            o = OUTPUT_BY_KEY[k]
            with column:
                st.markdown(f"**{o.name}**")
                chart = (charts.histogram(v, k, [("Median", float(np.median(v))), ("Best balance" if run.optimum.balanced is not None else "Best candidate", float(run.outputs[k].iloc[chosen]))])
                         if kind == "Histogram" else charts.cumulative(v, k))
                read = (f"Each bar is the share of the {len(v):,} candidates in this interval. The lines mark the median and the recommended candidate." if kind == "Histogram"
                        else "Read upwards from a value on the horizontal axis: the curve gives the share of candidates that reach at least this value.")
                ui.figure(chart, f"spread_{k}_{'histogram' if kind == 'Histogram' else 'reach'}", f"{kind} of predicted {o.name} over the candidates", read, run.outputs.loc[run.eligible, [k]])
    body = [([OUTPUT_BY_KEY[k].symbol + f" ({OUTPUT_BY_KEY[k].unit})", *(output(v, OUTPUT_BY_KEY[k]) for v in stats.loc[k])], "") for k in outputs]
    ui.html_table(["Output", *(c.replace("P", "") + "th percentile" if c[0] == "P" else c for c in stats.columns)], body)
    pce = stats.loc[TARGETS[3].key]
    ui.observations([f"Half of the candidates reach at least {pce['Median']:.2f}% PCE, one in twenty reaches {pce['P95']:.2f}%.",
                     f"The best candidate ({pce['Maximum']:.2f}%) is {pce['Maximum'] - pce['P95']:.2f} points above this top group, so such designs are rare in your ranges." if pce["Maximum"] - pce["P95"] > 1 else None])
    order = np.flatnonzero(run.eligible)[np.argsort(run.outputs[TARGETS[3].key].to_numpy()[run.eligible], kind="stable")]
    picks = {"Lowest": order[0], "25th percentile": order[len(order) // 4], "Median": order[len(order) // 2], "75th percentile": order[3 * len(order) // 4], "Highest": order[-1]}
    st.caption("A bar or a percentile stands for many cells. To look at a real one, choose the candidate closest to it in PCE.")
    inspector.inspect(run, run.model, {f"{n} PCE: candidate {r + 1:,}": from_candidate(run, int(r), f"{n} PCE candidate", "Distribution") for n, r in picks.items()}, f"spread_{run.id}", "Inspect a real candidate of this distribution")


def _correlations(run):
    st.header("Which quantities move together?", anchor=False)
    left, right = st.columns(2)
    with left:
        method = ui.switch(run, "Method", ["Spearman", "Pearson"], "correlation_method", help="Spearman compares ranks and sees every steady relation. Pearson sees straight lines only.")
    with right:
        part = ui.switch(run, "Pairs", ["Inputs and outputs", "Outputs", "Inputs"], "correlation_part")
    matrix, n = analysis.correlations(run, method.lower())
    outputs = [o.key for o in TARGETS if o.key in matrix]
    inputs = [k for k in run.settings.variable if k in matrix]
    rows, columns = {"Inputs and outputs": (inputs, outputs), "Outputs": (outputs, outputs), "Inputs": (inputs, inputs)}[part]
    ui.figure(charts.correlation(matrix, rows, columns), f"correlation_{method.lower()}_{part.split()[0].lower()}", f"{method} correlation matrix: {part.lower()}",
              f"{method} correlation of {n:,} candidates. +1: both always rise together, −1: one falls when the other rises, 0: no steady relation. Inputs with a fixed value are left out because they do not vary. "
              "A correlation near zero does not mean no effect: an optimum inside the range also gives zero.", matrix.reset_index(names="Quantity"))
    notes = []
    if part == "Inputs and outputs":
        for k in outputs:
            c = matrix.loc[inputs, k]
            top = c.abs().idxmax()
            notes.append(f"{OUTPUT_BY_KEY[k].symbol} follows {charts.short(top).lower()} most closely ({c[top]:+.2f}).")
    elif part == "Inputs" and len(inputs) > 1:
        off = matrix.loc[inputs, inputs].where(~np.eye(len(inputs), dtype=bool)).abs().max().max()
        notes.append(f"The largest correlation between two inputs is {off:.2f}. Inputs are sampled independently, except that the band gap has to fit the selenium content.")
    ui.observations(notes)
    st.caption("Correlations describe the trained model inside your ranges. They do not prove that one quantity causes the other.")
