"""Results: files of the study."""
import streamlit as st

from components import ui
from src import analysis, charts, explain_export, exporting
from src import influence as inf
from src.parameters import OUTPUT_BY_KEY, REBUILT, TARGETS


def downloads(run):
    st.header("Downloads", anchor=False)
    stamp = f"solvanta_{len(run.inputs)}_seed{run.settings.seed}"
    with st.container(horizontal=True, key="downloads"):
        if run.optimum is not None:
            st.download_button("Best configurations (CSV)", lambda: exporting.best_csv(run), f"{stamp}_best.csv", "text/csv", on_click="ignore")
        st.download_button("All predictions (CSV)", lambda: exporting.all_csv(run), f"{stamp}_all.csv", "text/csv", on_click="ignore")
        st.download_button("Report (PDF)", lambda: exporting.pdf_report(run), f"{stamp}_report.pdf", "application/pdf", on_click="ignore")
        if run.optimum is not None:
            st.download_button("Selection explained (PDF)", lambda: explain_export.selection_pdf(run), f"{stamp}_selection.pdf", "application/pdf", on_click="ignore")
            st.download_button("Selection explained (JSON)", lambda: explain_export.selection_json(run), f"{stamp}_selection.json", "application/json", on_click="ignore")
    st.caption("Every file includes the ranges, units, seed, objectives and timing of this run.")
    if run.optimum is None:
        return
    st.subheader("Complete study", anchor=False)
    st.markdown("One ZIP file with all tables, the main figures, the report and a description of every method: candidates, recommended and Pareto-optimal designs, how each one was selected, statistics, correlations, variance shares, interactions, SHAP values, "
                "average and single response curves, and the maps you have opened.")
    figures = st.checkbox("Include figures (PNG, 300 dpi, and SVG)", value=True, key=ui.key(run, "zip_figures"), persist_state="session")
    if st.button("Prepare the complete study", key=ui.key(run, "prepare_zip"), icon=":material/folder_zip:"):
        with st.spinner("Calculating what has not been opened yet and writing the files. This takes up to a minute."):
            st.session_state.study_zip = (run.id, exporting.study_zip(run, main_figures(run) if figures else ()))
    ready = st.session_state.get("study_zip")
    if ready and ready[0] == run.id:
        st.download_button(f"Complete study (ZIP, {len(ready[1]) / 1e6:.1f} MB)", ready[1], f"solvanta_study_{run.id}.zip", "application/zip", on_click="ignore", key=ui.key(run, "study_zip_file"))
    st.caption("SCAPS files are separate: use the SCAPS collection for the configurations you want to check.")


def main_figures(run):
    """[(file name, bytes)] of the figures that summarise the study."""
    from src.parameters import BY_KEY
    from src.alternatives import choices, reference_row
    found, u = [], ui.units(run)

    def add(name, build):
        try:
            chart = build()
        except analysis.Unavailable:
            return
        found.extend((f"{name}.{kind}", data) for kind, data in charts.both_pictures(chart).items())
    o = run.optimum
    if o.balanced is not None:
        x, y = o.objectives[:2]
        add(f"pareto_{x}_{y}", lambda: charts.scatter(run, x, y, {c.row: c.title for c in choices(run)}, reference_row(run)))
    for t in TARGETS:
        add(f"distribution_{t.key}", lambda t=t: charts.histogram(run.outputs[t.key].to_numpy()[run.eligible], t.key))
        if len(run.settings.variable) > 1:
            add(f"influence_{t.key}", lambda t=t: charts.influence_bars(inf.variance_table(inf.variance_shares(run), t.key)))
        add(f"shap_{t.key}", lambda t=t: charts.beeswarm(inf.explain(run).table(t.key), list(inf.explain(run).importance(t.key).Input), t.key, u))
    for k in run.settings.variable:
        def curve(k=k):
            t = analysis.response(run, k).table(REBUILT).dropna(subset="Mean")
            x = BY_KEY[k].from_model(t.x.to_numpy(), u[k])
            return charts.curves(t.assign(x=x, Value=t.Mean, Series="Average")[["x", "Value", "Series"]], REBUILT, k, u[k], band=t.assign(x=x, Low=t.P10, High=t.P90)[["x", "Low", "High"]])
        add(f"response_{k}_{OUTPUT_BY_KEY[REBUILT].symbol}", curve)
    return found
