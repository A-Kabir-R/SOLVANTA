"""Single prediction: one fully specified cell, without an optimisation."""
import streamlit as st

from components import inspector, ui
from components.response import one_input
from src import exporting, films
from src.configuration import from_inputs, single_csv
from src.formatting import number, with_unit
from src.parameters import BY_KEY, GAP, PARAMETERS, band_gap
from src.pipeline import Settings, run_optimisation
from src.validation import EXPLORATORY, IN_DOMAIN, check_range, classify

MIDDLE = "Middle of the trained ranges"


def _middle():
    x = {p.key: float(f"{(p.low * p.high) ** 0.5 if p.log else (p.low + p.high) / 2:.3g}") for p in PARAMETERS}
    return {**x, GAP: round(float(band_gap(x["Se_x"])), 3)}


def _options():
    found = {MIDDLE: _middle()}
    for f in films.FILMS:
        found[f"Film {f.name}, conditions of the SCAPS series"] = films.preset(f, films.scaps_condition(f)).iloc[0].to_dict()
        found[f"Film {f.name}, reported optical band gap"] = films.preset(f, films.scaps_condition(f), reported=True).iloc[0].to_dict()
    run = st.session_state.run
    if run is not None and run.optimum is not None:
        found |= {n: t.iloc[0].to_dict() for n, t in ui.references(run).items() if "candidate" in n}
    return found | {f"Collection: {c.name} ({c.id})": dict(c.inputs) for c in inspector.collection().values()}


def _fill(values, name):
    s = st.session_state
    s.single_name = name
    for p in PARAMETERS:
        unit = s.single_units.setdefault(p.key, p.unit)
        s.single[p.key] = float(values[p.key])
        s[f"one_{p.key}"] = float(f"{p.from_model(values[p.key], unit):.12g}")


def _store(p):
    """Full precision is kept as long as the researcher does not type another number."""
    entered = st.session_state[f"one_{p.key}"]
    st.session_state.single[p.key] = None if entered is None else p.to_model(entered, st.session_state.single_units[p.key])
    st.session_state.single_name = "Own configuration"


def _unit(p):
    s = st.session_state
    s.single_units[p.key] = s[f"one_unit_{p.key}"]
    if s.single[p.key] is not None:
        s[f"one_{p.key}"] = float(f"{p.from_model(s.single[p.key], s.single_units[p.key]):.12g}")


def predict(model):
    st.title("Single Prediction", anchor=False)
    st.markdown("Predict one cell with 12 fixed inputs. No optimisation is needed.")
    s = st.session_state
    if "single" not in s:
        s.single, s.single_units = {}, {}
        _fill(_middle(), MIDDLE)
    options = _options()
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    with a:
        start = st.selectbox("Start from", list(options), key="single_start")
    b.button("Fill in", on_click=lambda: _fill(options[st.session_state.single_start], st.session_state.single_start), width="stretch", key="single_fill")
    st.caption("For the films, only composition, thickness and band gap are measured. All electrical values are assumptions of the SCAPS series.")
    errors = _inputs()
    if errors:
        st.error("  \n".join(f"**{n}:** {t}" for n, t in errors.items()))
        return
    x = dict(s.single)
    st.button("Use the band gap of the composition" + f" ({with_unit(BY_KEY[GAP].from_model(float(band_gap(x['Se_x'])), s.single_units[GAP]), s.single_units[GAP], 4)})", key="single_gap", type="tertiary",
              on_click=lambda: _fill({**s.single, GAP: float(band_gap(s.single["Se_x"]))}, "Own configuration"))
    config = from_inputs(x, s.single_name, "Single prediction")
    domain = int(classify(config.table())[0])
    st.header("Prediction", anchor=False)
    if domain != IN_DOMAIN:
        kind = "an extrapolation. Errors were still small in tests of this region, but larger than inside the trained ranges" if domain == EXPLORATORY else "not supported. The model was never tested here, or it failed in tests"
        st.warning(f"**This prediction is {kind}.**")
        if not st.checkbox("I understand that this is exploratory only. Show the prediction.", key=f"accept_{config.id}"):
            return
    with st.container(border=True, key="main_card"):
        result = inspector.show(config, model, s.single_units, "single")
        with st.container(horizontal=True):
            st.download_button("Prediction (CSV)", lambda: single_csv(result), f"solvanta_{config.id}.csv", "text/csv", on_click="ignore", key="single_csv")
            st.download_button("Prediction (PDF)", lambda: exporting.single_pdf(result, dict(s.single_units)), f"solvanta_{config.id}.pdf", "application/pdf", on_click="ignore", key="single_pdf")
    _sensitivity(model, config)


def _inputs():
    s, errors = st.session_state, {}
    with st.container(key="single_form"):
        for row in [PARAMETERS[i:i + 3] for i in range(0, len(PARAMETERS), 3)]:
            for column, p in zip(st.columns(3, gap="medium"), row):
                with column:
                    unit = s.single_units[p.key]
                    left, right = st.columns([1.7, 1], vertical_alignment="bottom")
                    s.setdefault(f"one_{p.key}", float(f"{p.from_model(s.single[p.key], unit):.12g}"))
                    s.setdefault(f"one_unit_{p.key}", unit)
                    left.number_input(p.name, key=f"one_{p.key}", step=0.01, format="%.4e" if p.quantity == "concentration" else "%.6g", on_change=_store, args=(p,), help=f"{p.symbol}. {p.help}")
                    right.selectbox(f"Unit of {p.name}", p.units, key=f"one_unit_{p.key}", label_visibility="collapsed", on_change=_unit, args=(p,), disabled=len(p.units) == 1)
                    st.caption(f"Trained: {number(p.from_model(p.low, unit))} to {with_unit(p.from_model(p.high, unit), unit)}")
                    message = "Enter a number." if s.single[p.key] is None else check_range(p.key, s.single[p.key], s.single[p.key])
                    if message:
                        errors[p.name] = message
    return errors


def _sensitivity(model, config):
    """One-at-a-time curves for this cell. The range is chosen here because there is no study it could come from."""
    st.header("What changes if one input changes?", anchor=False)
    st.markdown("All other inputs stay at the values above (one-at-a-time sensitivity). To vary several inputs, define a study in step 1.")
    s = st.session_state
    a, b, c = st.columns([1.5, 1, 1], vertical_alignment="bottom")
    with a:
        key = st.selectbox("Input that changes", [p.key for p in PARAMETERS], index=3, format_func=lambda k: BY_KEY[k].name, key="single_vary", persist_state="session")
    p, unit = BY_KEY[key], s.single_units[key]
    low = b.number_input(f"From ({unit})", value=float(f"{p.from_model(p.low, unit):.12g}"), format="%.6g", key=f"vary_low_{key}_{unit}")
    high = c.number_input(f"To ({unit})", value=float(f"{p.from_model(p.high, unit):.12g}"), format="%.6g", key=f"vary_high_{key}_{unit}")
    entered = {q.key: (config.inputs[q.key], config.inputs[q.key], q.unit) for q in PARAMETERS}
    if low is not None and high is not None and low == high:
        st.info("Enter two different values.")
        return
    from src.parameters import REBUILT
    settings = Settings({**entered, key: (low, high, unit)}, (REBUILT,), 64, 2027, allow_extrapolation=True)
    problems = settings.problems()
    if problems:
        st.error("  \n".join(f"**{n}:** {t}" for n, t in problems.items()))
        return
    found = s.get("single_run")
    if found is None or found.settings != settings:
        found = s.single_run = run_optimisation(settings, model)
    one_input(found, key, "single", base=config)
