"""Model information: what the predictions are based on, how good they are and where they stop."""
import streamlit as st

from components import ui
from src import charts, influence, reference, robust
from src.formatting import number, with_unit
from src.parameters import FIXED_CONDITIONS, GAP_MARGIN, OUTPUT_BY_KEY, PARAMETERS, REBUILT, TARGETS
from src.physics import DERIVED
from src.uncertainty import LEVELS, available

SECTIONS = ["Basis", "Validation", "Inputs and equations", "Methods", "Limits"]


def model_info(model):
    st.title("Model and Limits", anchor=False)
    st.markdown("SOLVANTA predicts what a SCAPS-1D simulation would give. It is a trained substitute for these simulations. **No cell was fabricated, and no prediction is a measured performance.**")
    section = st.segmented_control("Topic", SECTIONS, default=SECTIONS[0], required=True, key="info_section", persist_state="session", label_visibility="collapsed")
    {"Basis": _basis, "Validation": lambda: _validation(model), "Inputs and equations": _inputs, "Methods": _methods, "Limits": _limits}[section]()


def _basis():
    st.header("Where the model comes from", anchor=False)
    st.markdown(f"""- **Question of the project:** which CdSe(x)Te(1−x) absorber film gives the best solar cell, and which measurement would decide it?
- **Films:** three films (C-103, C-104, C-105) were grown by close-spaced sublimation. Composition, thickness and optical band gap were measured. Lifetime, doping, mobility and contacts were not.
- **Simulations:** 3,376 valid SCAPS-1D runs of the cell back contact / p-CdSeTe / 50 nm ZnO / 500 nm SnO₂:F. The same in all: {', '.join(FIXED_CONDITIONS)}.
- **Training:** 2,041 of them (Group B), spread over all 12 inputs. The other groups were used for tests only.
- **Models:** 21 classical machine-learning methods were compared by five-fold cross-validation. The Gaussian Process was the best for all four outputs on this dataset. That is not a statement about other datasets.
- **Gaussian Process here:** one model each for Voc, Jsc, FF and PCE, with an anisotropic kernel (one length scale for each input). {_logs()} inputs enter on a logarithmic scale. The application uses the original fitted models without any new training.""")
    st.subheader("Direct and rebuilt PCE", anchor=False)
    st.markdown("PCE is calculated from the predicted Voc × Jsc × FF (100 mW/cm²). The four values then always fit together, and the result was closer to SCAPS:")
    ui.html_table(["Average error of PCE (points)", "Predicted directly", "Rebuilt"], [([a, b, c], "") for a, b, c in (("996 separate benchmark cells", "0.266", "0.228"), ("Group C, inside the ranges", "0.287", "0.241"), ("Group E, three films", "0.243", "0.191"),
                  ("Thickness 3.3 to 4 µm", "0.346", "0.305"), ("Lifetime 50 to 200 ns", "0.373", "0.448"), ("All three inputs outside", "1.748", "1.823"))])
    st.caption("Rebuilding is not better everywhere: for lifetimes beyond the trained range, the direct prediction is closer. Such candidates are exploratory only.")


def _logs():
    words = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight"]
    return words[sum(p.log for p in PARAMETERS)]


def _validation(model):
    st.header("How close are the predictions to SCAPS?", anchor=False)
    st.markdown("Comparison with existing SCAPS simulations. None of these rows was used for training, and no new simulation was made.")
    if reference.results() is None:
        st.info("The file data/scaps_results.csv with the existing SCAPS results is not part of this installation. The summary of the research project: R² 0.988 (Voc), 0.995 (Jsc), 0.989 (FF) and 0.994 (PCE) on 996 separate cells.")
        return
    a, b = st.columns([1.6, 1], vertical_alignment="bottom")
    name = a.selectbox("Simulations", list(reference.GROUPS), format_func=lambda g: reference.GROUPS[g][0], key="validation_group", persist_state="session")
    with b:
        symbol = st.segmented_control("Output", list(ui.SYMBOLS)[::-1], default="PCE", required=True, key="validation_output", persist_state="session")
    st.caption(reference.GROUPS[name][1])
    with st.skeleton(height=420):
        scores, P = reference.compare(model, name)
        output, q = ui.SYMBOLS[symbol], reference.group(name)
        t = q[["Simulation_ID"]].assign(SCAPS=q[output].to_numpy(float), Model=P[output].to_numpy())
        ui.figure(charts.parity(t, output), f"validation_{name}_{output}", f"Predicted against simulated {OUTPUT_BY_KEY[output].name}", "One dot for each SCAPS simulation. On the line, prediction and simulation agree. All inputs of a pair are identical.", t)
    rows = []
    for r in scores.itertuples(index=False):
        o = OUTPUT_BY_KEY[r.Output]
        d = o.decimals + 1
        rows.append(([o.name, f"{r.Rows:,}", f"{r.MAE:.{d}f} {o.error_unit}", f"{r.RMSE:.{d}f} {o.error_unit}", f"{r.R2:.3f}", f"{r.Bias:+.{d}f} {o.error_unit}"], ""))
    ui.html_table(["Output", "Cells", "Mean absolute error", "RMSE", "R²", "Bias (model − SCAPS)"], rows)
    worst = scores.loc[scores.Output == REBUILT].iloc[0]
    benchmark = reference.compare(model, "Benchmark")[0]
    base = benchmark.loc[benchmark.Output == REBUILT, "MAE"].iloc[0]
    ui.observations([f"Rebuilt PCE is off by {worst.MAE:.2f} points on average in this group" + (f", {worst.MAE / base:.1f} times the error of the benchmark cells." if name != "Benchmark" else ".")])
    if available(model):
        from src.uncertainty import coverage
        st.subheader("Do the intervals hold?", anchor=False)
        groups = [g for g in reference.GROUPS if g in model.uncertainty["coverage"]]
        ui.html_table(["Cells inside the interval of rebuilt PCE", *(f"{v:.0%} interval" for v in LEVELS)], [([reference.GROUPS[g][0], *(f"{100 * coverage(model, g, REBUILT, v):.0f}%" for v in LEVELS)], "") for g in groups])
        st.caption("Group C is not listed because it sets the width of the intervals. Outside the trained ranges the intervals are too narrow and must not be trusted.")


def _inputs():
    st.header("The 12 inputs", anchor=False)
    ui.html_table(["Input", "Trained range", "Scale", "Source in this project"], [([p.name, f"{number(p.low)} to {with_unit(p.high, p.unit)}", "logarithmic" if p.log else "linear",
                  "measured for the three films" if p.key in ("Se_x", "Thickness_um") else "from the composition, optical gap measured" if p.key == "Eg_eV" else "assumed, never measured"], "") for p in PARAMETERS])
    st.caption(f"In the training data, the band gap differs by at most {GAP_MARGIN:g} eV from the value calculated from the composition.")
    st.subheader("Derived quantities", anchor=False)
    st.markdown("They follow from the inputs with the equations of the SCAPS models and are written into the exported files.")
    ui.html_table(["Quantity", "Unit", "Equation"], [([name, unit or "none", equation], "") for name, unit, equation in DERIVED.values()])
    st.markdown("Changing the hole mobility at a fixed mobility ratio also changes the electron mobility. Changing the lifetime means changing the bulk defect density. Changing the selenium content moves the band gap, the affinity and the permittivity.")


def _methods():
    st.header("How the results are calculated", anchor=False)
    st.markdown(f"""- **Candidates:** scrambled Sobol sequence, logarithmic for inputs that span orders of magnitude. The same seed gives the same candidates.
- **Best balance:** the smallest largest shortfall from the individual maxima. No weights. Pareto set: exact, over all candidates considered.
- **Variance shares:** first-order indices after Saltelli (2010), total indices after Jansen, on a Saltelli design of {influence.BASE_POINTS:,} base points inside your ranges. Interactions: total interaction index after Liu and Owen (2006).
- **SHAP values:** {influence.EXPLAINED} candidates, {influence.PATHS} random paths each with their mirrored order, background of candidates from your study. PCE is explained as one function.
- **Average curves (partial dependence):** the input moves through a grid while every reference candidate keeps its other values. PCE is rebuilt for each candidate before averaging. Unsupported points are left out and counted.
- **One-at-a-time curves:** the same for one configuration. **Single curves (ICE):** one for each reference candidate.
- **Conditional curves:** the same average with a second input held at a value, a slice through the two-input partial dependence. It is not the average over candidates that happen to have this value.
- **Robust designs:** {robust.DESIGNS} designs, each under the same {robust.SCENARIOS} scenarios.
- **Crossovers:** linear interpolation between grid points, on the scale of the input.""")
    st.subheader("What the words mean", anchor=False)
    st.markdown("""- **Sensitivity:** how one prediction changes when one input changes.
- **Importance:** how much an input contributes over the whole study.
- **Correlation:** whether two quantities move together in the sample.
- **Cause:** none of them proves it. They describe the trained model, which learned from simulations.""")


def _limits():
    st.header("Where the predictions stop", anchor=False)
    st.markdown("""- **Substitute model:** the predictions copy SCAPS-1D with its assumptions. Grain boundaries, selenium gradients, and a link between selenium and lifetime are not included.
- **No measured cell:** agreement with SCAPS is not experimental validation.
- **Doping above 3 × 10¹⁶ cm⁻³:** the average error grows from 11 to 70 mV in Voc and from 1.3 to 5.6 points in FF. Such candidates are never recommended.
- **Thickness up to 4 µm or lifetime up to 200 ns:** tested with small errors. Shown as exploratory, recommended only if you accept it.
- **Everything else outside the ranges:** never tested.
- **Inside the ranges:** not every combination is covered equally well. The isolation value shows sparse regions.
- **Best candidate:** the best among the evaluated ones, not a proven optimum. Differences below the typical model error mean little.""")
    ui.html_table(["Output", "Typical error inside the ranges"], [([o.name, f"±{o.typical_error:g} {o.error_unit}"], "") for o in TARGETS])
    st.subheader("SCAPS files", anchor=False)
    st.markdown("""- The writer reproduces all 3,395 original SCAPS models of the project line by line from their inputs.
- Files from this application are checked for structure when they are written. **One** of them, the recommended cell of the default study, was also loaded and run in SCAPS 3.3.09 (2 January 2027). SCAPS loaded all values correctly and gave 0.953 V, 29.80 mA/cm², 82.8% and 23.5% PCE. Predicted were 0.941 V, 29.60 mA/cm², 82.2% and 22.9%. One cell shows that the files work, not how accurate the model is.
- The absorption of CdSeTe is the CdTe table delivered with SCAPS, moved to the band gap of the layer, as in the training data. It is not a measured absorption spectrum.""")
    st.subheader("Open questions of the project", anchor=False)
    st.markdown("""- The thickness of C-104 is printed as 390 and as 290 nm in the project report. 390 nm is used and marked as provisional.
- The optical band gaps of C-104 and C-105 are swapped between two tables of that report.
- The most useful next step is to measure lifetime, mobility and doping of the three films.""")
