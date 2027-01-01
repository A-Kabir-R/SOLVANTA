"""SOLVANTA: explore solar-cell configurations with trained machine-learning models. Start with:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

from components.collection import collection_page
from components.graphics import MARK, draw
from components.home import home
from components.inspector import collection
from components.model_info import model_info
from components.objective_selector import objective_selector, selected
from components.parameter_inputs import default_form, parameter_inputs
from components.predict import predict
from components.results import results
from components.sampling_controls import DEFAULT_CANDIDATES, DEFAULT_SEED, sampling_controls
from src.model_loader import load_model
from src.parameters import TARGETS
from src.pipeline import Settings, SettingsError, run_optimisation
from src.validation import MAY_EXTRAPOLATE, beyond_training

ROOT = Path(__file__).parent
STEPS = {"parameters": "1. Define Parameters", "objectives": "2. Select Objectives", "results": "3. Explore Results"}
TOOLS = {"predict": "Single Prediction", "collection": "SCAPS Collection", "model": "Model and Limits"}

st.set_page_config(page_title="SOLVANTA", page_icon=str(ROOT / "assets/images/icon.png"), layout="wide")
st.html(ROOT / "assets/styles/main.css")


@st.cache_resource(show_spinner="Loading the four trained models")
def model():
    return load_model()             # once per server, shared by all sessions


def start_state():
    s = st.session_state
    s.setdefault("view", "home")
    s.setdefault("form", default_form())
    s.setdefault("objectives", {o.key: True for o in TARGETS})
    s.setdefault("direct_pce", False)
    s.setdefault("count", DEFAULT_CANDIDATES)
    s.setdefault("seed", DEFAULT_SEED)
    s.setdefault("run", None)


def go(view):
    st.session_state.view = view


def header():
    view = st.session_state.view
    with st.container(key="topbar"):
        brand, steps = st.columns([1, 4.6], vertical_alignment="center")
        with brand.container(key="brand"):
            draw(MARK)
            st.button("SOLVANTA", on_click=go, args=("home",), type="tertiary", key="go_home", help="Back to the start page")
        with steps.container(key=f"steps_{view}", horizontal=True, horizontal_alignment="right"):
            if view != "home":
                for name, label in STEPS.items():
                    st.button(label, on_click=go, args=(name,), type="tertiary", key=f"go_{name}", disabled=name == "results" and st.session_state.run is None)
            for name, label in TOOLS.items():
                n = len(collection()) if name == "collection" else 0
                st.button(label + (f" ({n})" if n else ""), on_click=go, args=(name,), type="tertiary", key=f"go_{name}")


def current_settings(count, objectives, seed, allow):
    entered = {k: (v["min"], v["max"], v["unit"]) for k, v in st.session_state.form.items()}
    return Settings(entered, objectives, count, seed, allow)


def parameters_view():
    st.title("Define Parameters", anchor=False)
    valid = parameter_inputs()
    if not valid:
        st.error("Correct the marked ranges to continue.")
    st.button("Continue to objectives", type="primary", on_click=go, args=("objectives",), disabled=not valid, key="continue")


def objectives_view():
    st.title("Select Objectives", anchor=False)
    objectives = objective_selector()
    count, seed = sampling_controls()
    settings = current_settings(count or 0, objectives, seed or 0, False)
    problems = {k: v for k, v in settings.problems().items() if k not in ("Objectives", "Candidates")}
    for name, text in problems.items():
        st.error(f"**{name}:** {text}")
    if not problems and settings.warnings():
        st.warning(f"**Extrapolation risk.** {len(settings.warnings())} of your ranges go beyond the trained ranges. Predictions there can be far off. Candidates outside are evaluated but not recommended.")
        ranges = settings.ranges()
        if any(beyond_training(k, *ranges[k]) for k in MAY_EXTRAPOLATE):
            text = "I accept exploratory candidates: thickness up to 4 µm or lifetime up to 200 ns. The errors stayed small there in tests. Doping beyond its range stays excluded."
            settings = current_settings(count or 0, objectives, seed or 0, st.checkbox(text, key="allow_extrapolation"))
    ready = bool(objectives) and count is not None and seed is not None and not problems
    if st.button(f"Evaluate {count:,} candidates" if count else "Evaluate candidates", type="primary", disabled=not ready, key="evaluate"):
        bar = st.progress(0.0, "Sampling the candidates")
        try:
            st.session_state.run = run_optimisation(settings, model(), lambda done, n: bar.progress(done / n, f"Predicted {done:,} of {n:,} candidates"))
        except MemoryError:
            st.error(f"This computer does not have enough free memory for {count:,} candidates. Choose a smaller number and try again.")
        except (SettingsError, ValueError) as problem:
            st.error(str(problem))
        else:
            if st.session_state.get("study_zip"):
                del st.session_state.study_zip          # belongs to the earlier study
            go("results")
            st.rerun()


def results_view():
    run = st.session_state.run
    if run is None:
        go("parameters")
        st.rerun()
    st.title("Explore Results", anchor=False)
    s = run.settings
    now = current_settings(st.session_state.count, selected(), st.session_state.seed, s.allow_extrapolation)
    if now != s:
        st.info("You changed the settings after this run. The results below belong to the earlier settings. Evaluate again in step 2 to update them.")
    results(run)


def scroll_to_top():
    """Without this, a new step would open at the scroll position of the previous one."""
    view = st.session_state.view
    if st.session_state.get("shown_view") != view:
        st.session_state.shown_view = view
        st.session_state.moves = st.session_state.get("moves", 0) + 1
    st.html(f"<script>/* {st.session_state.moves} */ document.querySelector('[data-testid=\"stMain\"]')?.scrollTo(0, 0)</script>", unsafe_allow_javascript=True)


start_state()
header()
scroll_to_top()
{"home": lambda: home(go), "parameters": parameters_view, "objectives": objectives_view, "results": results_view, "predict": lambda: predict(model()),
 "collection": lambda: collection_page(model()), "model": lambda: model_info(model())}[st.session_state.view]()
st.html('<footer>All results are machine-learning predictions of simulated solar cells, not measurements. Check promising configurations with SCAPS before fabrication.</footer>')
