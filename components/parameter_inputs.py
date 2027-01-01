"""Step 1: minimum, maximum and unit for each of the 12 inputs."""
import streamlit as st

from src.films import FILMS, gap_of
from src.formatting import number, with_unit
from src.parameters import BY_KEY, GAP, PARAMETERS
from src.validation import beyond_training, check_range, gap_against_composition, trained_gaps


def default_form():
    return {p.key: {"min": float(p.low), "max": float(p.high), "unit": p.unit} for p in PARAMETERS}


def _store(key, part):
    st.session_state.form[key][part] = st.session_state[f"{part}_{key}"]


def _change_unit(p):
    """The physical values stay the same: 0.18 µm becomes 180 nm."""
    entry, new = st.session_state.form[p.key], st.session_state[f"unit_{p.key}"]
    for part in ("min", "max"):
        if entry[part] is not None:
            entry[part] = float(f"{p.from_model(p.to_model(entry[part], entry['unit']), new):.12g}")
            st.session_state[f"{part}_{p.key}"] = entry[part]
    entry["unit"] = new


def _reset():
    st.session_state.form = default_form()
    for p in PARAMETERS:
        for part in ("min", "max", "unit"):
            st.session_state.pop(f"{part}_{p.key}", None)


def _use_film(film):
    """Fix what was measured on a film. The electrical inputs keep their ranges because nobody measured them."""
    for key, value in {"Se_x": film.se, GAP: round(gap_of(film), 4), "Thickness_um": film.thickness_um}.items():
        entry = st.session_state.form[key]
        entry["min"] = entry["max"] = float(f"{BY_KEY[key].from_model(value, entry['unit']):.12g}")
        for part in ("min", "max"):
            st.session_state[f"{part}_{key}"] = entry[part]


def _limits(p):
    """The entered range in training units."""
    entry = st.session_state.form[p.key]
    return tuple(None if entry[e] is None else p.to_model(entry[e], entry["unit"]) for e in ("min", "max"))


def _status(p, entry):
    """Text beside the inputs: an error, a warning or the trained range. Returns (html, has_error)."""
    unit = entry["unit"]
    trained = f"{number(p.from_model(p.low, unit))} to {with_unit(p.from_model(p.high, unit), unit)}"
    model_unit = f" Model unit: {p.unit}." if unit != p.unit else ""
    lo, hi = _limits(p)
    error = check_range(p.key, lo, hi)
    if error:
        return f'<p class="status bad" role="alert"><b>{error}</b> Trained range: {trained}.</p>', True
    warning = beyond_training(p.key, lo, hi)
    selenium = _limits(BY_KEY["Se_x"])
    if p.key == GAP and not check_range("Se_x", *selenium):         # the trained gaps depend on the composition
        warning = warning or gap_against_composition(selenium, (lo, hi))
        own = [f"{g:.2f}" for g in trained_gaps(*selenium)]
        if own != [f"{p.low:.2f}", f"{p.high:.2f}"]:
            trained += " overall, " + " to ".join(number(p.from_model(float(g), unit)) for g in own) + f" {unit} for your selenium content"
    if warning:
        return f'<p class="status warn">{warning} Trained range: {trained}.{model_unit}</p>', False
    fixed = " Fixed value." if lo == hi else ""
    return f'<p class="status">{trained}.{model_unit}{fixed}</p>', False


def parameter_inputs():
    """Draw all rows. Returns True if every range is valid."""
    left, middle, right = st.columns([5, 1.4, 1], vertical_alignment="center")
    with left:
        st.markdown("Enter a minimum and a maximum for each input, in the unit you prefer. To keep an input fixed, make both values equal. Every later analysis uses these ranges.")
    with middle.popover("Use a film", width="stretch"):
        st.markdown("Fixes composition, band gap and thickness to one film of the project. The electrical inputs keep their ranges, because they were never measured.")
        for f in FILMS:
            st.button(f"{f.name}: x = {f.se:g}, {f.thickness_um * 1000:.0f} nm" + (" (provisional)" if f.name == "C-104" else ""), key=f"film_{f.name}", on_click=_use_film, args=(f,), width="stretch")
    right.button("Reset all", on_click=_reset, width="stretch", help="Return to the trained ranges and the units of the model.")

    valid, group = True, None
    widths = [3.1, 1.5, 1.5, 1.5, 3.6]
    with st.container(key="param_head"):
        for column, text in zip(st.columns(widths), ("Input", "Minimum", "Maximum", "Unit", "Trained range")):
            column.html(f"<span>{text}</span>")
    for p in PARAMETERS:
        if p.group != group:
            group = p.group
            st.subheader(group, anchor=False)
        entry = st.session_state.form[p.key]
        for part in ("min", "max", "unit"):
            st.session_state.setdefault(f"{part}_{p.key}", entry[part])
        with st.container(key=f"param_{p.key}"):
            name, low, high, unit, status = st.columns(widths, vertical_alignment="center")
            name.markdown(f"**{p.name}**", help=f"{p.symbol}. {p.help}")
            for column, part, word in ((low, "min", "minimum"), (high, "max", "maximum")):
                column.number_input(f"{p.name}, {word}", key=f"{part}_{p.key}", step=0.01, format="%.4e" if p.quantity == "concentration" else "%.6g", label_visibility="collapsed",
                                    on_change=_store, args=(p.key, part))
            unit.selectbox(f"{p.name}, unit", p.units, key=f"unit_{p.key}", label_visibility="collapsed", on_change=_change_unit, args=(p,), disabled=len(p.units) == 1)
            text, bad = _status(p, entry)
            status.html(text)
            valid &= not bad
    return valid
