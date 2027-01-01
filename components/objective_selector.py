"""Step 2, first part: which outputs to maximise."""
import streamlit as st

from src.parameters import DIRECT, OUTPUT_BY_KEY, REBUILT, TARGETS


def _store(key):
    st.session_state.objectives[key] = st.session_state[f"obj_{key}"]


def _store_direct():
    st.session_state.direct_pce = st.session_state.use_direct


def selected():
    """The chosen objectives in fixed order, as the optimisation needs them."""
    s = st.session_state
    return tuple(DIRECT if o.key == REBUILT and s.direct_pce else o.key for o in TARGETS if s.objectives[o.key])


def objective_selector():
    """Returns the selected outputs, in fixed order."""
    st.subheader("What should be maximised?", anchor=False)
    st.markdown("Select one or more. All four outputs are always predicted and shown.")
    with st.container(key="objectives"):
        for column, o in zip(st.columns(4), TARGETS):
            st.session_state.setdefault(f"obj_{o.key}", st.session_state.objectives[o.key])
            with column.container(border=True):
                st.checkbox(f"**Maximise {o.symbol}**", key=f"obj_{o.key}", on_change=_store, args=(o.key,))
                st.caption("Efficiency, %" if o.key == REBUILT else f"{o.name}, {o.unit}")
    with st.expander("How PCE is calculated"):
        st.markdown("PCE = Voc × Jsc × FF / 100 from the three predictions, at 100 mW/cm². The four values then always fit together, and on 996 separate SCAPS cells the average error was "
                    f"{OUTPUT_BY_KEY[REBUILT].typical_error:g} points instead of {OUTPUT_BY_KEY[DIRECT].typical_error:g} for the PCE predicted directly. Both are shown in the results.")
        st.session_state.setdefault("use_direct", st.session_state.direct_pce)
        st.checkbox("Rank by the directly predicted PCE instead (for comparison with earlier results)", key="use_direct", on_change=_store_direct)
    chosen = selected()
    if not chosen:
        st.error("Select at least one objective.")
    return chosen
