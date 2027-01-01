"""Step 3: one study, looked at from different questions. Only the chosen section is calculated, and every result is kept with the study."""
import streamlit as st

from components import ui
from components.candidates import candidates
from components.downloads import downloads
from components.influence import influence
from components.interactions import interactions
from components.materials import materials
from components.overview import overview, verdict
from components.reliability import reliability
from components.response import response
from src.analysis import Unavailable
from src.parameters import BY_KEY

SECTION = "section"
SECTIONS = {"Best designs": overview, "Distribution": candidates, "Influence": influence, "Response": response, "Interactions": interactions, "Materials": materials, "Reliability": reliability, "Downloads": downloads}


def results(run):
    s = run.settings
    fixed = [BY_KEY[k].name.lower() for k in BY_KEY if k not in s.variable]
    st.caption(f"Study {run.id}: {len(run.inputs):,} candidates, {len(s.variable)} input{'s' if len(s.variable) != 1 else ''} with a range" + (f", fixed: {', '.join(fixed)}" if fixed else "") + ". All sections use these ranges.")
    sections = {k: v for k, v in SECTIONS.items() if k != "Interactions" or len(s.variable) > 1}
    with st.container(key="sections"):
        name = st.segmented_control("Section", list(sections), default="Best designs", key=ui.key(run, SECTION), required=True, persist_state="session", label_visibility="collapsed")
    if run.optimum is None and name not in ("Best designs", "Materials", "Downloads"):
        verdict(run)
        st.info("The other analyses describe candidates that may be recommended, and this study has none.")
        return
    try:
        sections[name](run)
    except Unavailable as reason:
        st.info(str(reason))
