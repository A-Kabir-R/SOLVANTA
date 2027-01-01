"""Start page."""
import streamlit as st

from components import graphics
from src.parameters import FIXED_CONDITIONS, REBUILT, TARGETS

R2 = {"Voc_V": 0.986, "Jsc_mAcm2": 0.995, "FF_pct": 0.988, REBUILT: 0.995}        # five-fold cross-validation, research project


def home(go):
    with st.container(key="hero"):
        text, picture = st.columns([1, 1.08], gap="large", vertical_alignment="center")
        with text:
            st.html('<div class="hero-text"><h1>SOLVANTA</h1><p class="tagline">Where Materials Meet Intelligence.</p>'
                    '<p class="subtitle">Intelligent Solar Cell Prediction &amp; Multi-Objective Optimisation.</p>'
                    '<p class="lede">Explore photovoltaic material configurations and discover promising solar-cell performance combinations using machine learning.</p></div>')
            with st.container(horizontal=True):
                st.button("Start Optimisation", type="primary", on_click=go, args=("parameters",), key="start")
                st.button("Predict One Cell", on_click=go, args=("predict",), key="start_single")
        with picture:
            graphics.solar_cell()

    st.header("From your ranges to the best configurations", anchor=False)
    graphics.workflow()

    st.header("What the predictions are based on", anchor=False)
    left, right = st.columns([1, 1.08], gap="large", vertical_alignment="center")
    with left:
        graphics.absorber()
    with right:
        st.markdown("Four Gaussian Process models, one for each output, were trained on **2,041 SCAPS-1D simulations** of CdSe<sub>x</sub>Te<sub>1−x</sub> "
                    "thin-film cells. They reproduce SCAPS within the errors below, as long as all inputs stay inside the trained ranges.", unsafe_allow_html=True)
        rows = "".join(f"<tr><th scope='row'>{o.name} ({o.symbol})</th><td>±{o.typical_error:g} {o.error_unit}</td><td>{R2[o.key]:.3f}</td></tr>" for o in TARGETS)
        st.html(f"<div class='scroll'><table class='plain'><thead><tr><th scope='col'>Output</th><th scope='col'>Average error</th><th scope='col'>R²</th></tr></thead><tbody>{rows}</tbody></table></div>")
        st.caption("Five-fold cross-validation against SCAPS, not against measured cells. No cell was fabricated for this model. "
                   f"The same in every simulation: {', '.join(FIXED_CONDITIONS)}.")
