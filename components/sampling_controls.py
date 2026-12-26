"""Step 2, second part: number of candidates and random seed."""
import os
import secrets

import streamlit as st

from src.sampling import DEFAULT_CANDIDATES, MIN_CANDIDATES

MAX_CANDIDATES = int(os.environ.get("SOLVANTA_MAX_CANDIDATES", 100_000))        # lower it on a small server
QUICK = [n for n in (1_000, 5_000, 10_000, 25_000, 50_000, 100_000) if n <= MAX_CANDIDATES]
DEFAULT_SEED = 2027


def _set_count(source):
    """The number field, the slider and the quick buttons always show the same count."""
    value = st.session_state[source]
    if value is None:
        if source == "count_quick":                     # clicking the active button again must not clear it
            st.session_state.count_quick = st.session_state.count
        else:
            st.session_state.count = None
        return
    st.session_state.count = int(value)
    _sync()


def _sync():
    n = st.session_state.count
    st.session_state.count_number = n
    st.session_state.count_slider = min(max(n, MIN_CANDIDATES), MAX_CANDIDATES)
    st.session_state.count_quick = n if n in QUICK else None


def _set_seed():
    st.session_state.seed = st.session_state.seed_number


def _new_seed():
    st.session_state.seed = st.session_state.seed_number = secrets.randbelow(2**31)


def sampling_controls():
    """Returns (count, seed). A value that cannot be used is returned as None."""
    st.subheader("Number of Candidate Samples", anchor=False)
    st.markdown("Each candidate is one combination of the 12 inputs that the model evaluates. It is not an experiment, a new SCAPS simulation or a fabricated cell.")
    if "count_number" not in st.session_state:
        _sync()
    st.session_state.setdefault("seed_number", st.session_state.seed)
    with st.container(border=True, key="sampling"):
        number, quick = st.columns([1, 2.6], vertical_alignment="bottom")
        number.number_input("Candidates", step=1000, format="%d", key="count_number", on_change=_set_count, args=("count_number",))
        quick.pills("Quick selection", QUICK, format_func=lambda n: f"{n:,}", key="count_quick", wrap=True, on_change=_set_count, args=("count_quick",))
        st.slider("Candidates (slider)", MIN_CANDIDATES, MAX_CANDIDATES, step=500, format="localized", key="count_slider", on_change=_set_count, args=("count_slider",), label_visibility="collapsed")
        count = st.session_state.count
        if count is None or not MIN_CANDIDATES <= count <= MAX_CANDIDATES:
            st.error(f"Choose between {MIN_CANDIDATES:,} and {MAX_CANDIDATES:,} candidates. This limit protects the server; the request is not reduced automatically.")
            count = None
        seed, new, note = st.columns([1, 0.7, 1.9], vertical_alignment="bottom")
        seed.number_input("Random seed", step=1, format="%d", key="seed_number", on_change=_set_seed)
        new.button("New seed", on_click=_new_seed, width="stretch")
        note.caption("Scrambled Sobol sampling. The same seed, count and ranges always give the same candidates. "
                     "Thickness, lifetime, doping, both mobility inputs and interface recombination are sampled evenly on a logarithmic scale. "
                     "The band gap of each candidate fits its selenium content.")
        value = st.session_state.seed
        if value is None or not 0 <= value < 2**32:
            st.error("The random seed must be a whole number from 0 to 4,294,967,295.")
            value = None
    return count, value
