"""Step 2, first part: which outputs to maximise."""
import streamlit as st

from src.parameters import OUTPUTS


def _store(key):
    st.session_state.objectives[key] = st.session_state[f"obj_{key}"]


def objective_selector():
    """Returns the selected outputs, in fixed order."""
    st.subheader("What should be maximised?", anchor=False)
    st.markdown("Select one or more. All four outputs are always predicted and shown.")
    with st.container(key="objectives"):
        for column, o in zip(st.columns(4), OUTPUTS):
            st.session_state.setdefault(f"obj_{o.key}", st.session_state.objectives[o.key])
            with column.container(border=True):
                st.checkbox(f"**Maximise {o.symbol}**", key=f"obj_{o.key}", on_change=_store, args=(o.key,))
                st.caption(f"{o.name}, {o.unit}")
    chosen = tuple(o.key for o in OUTPUTS if st.session_state.objectives[o.key])
    if not chosen:
        st.error("Select at least one objective.")
    return chosen
