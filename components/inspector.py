"""One configuration in detail, and the collection of configurations for SCAPS. Every view uses these functions, so there is one export path."""
import streamlit as st

from components import ui
from src import scaps_export
from src.configuration import evaluate, facts_json
from src.formatting import number, output, with_unit
from src.parameters import BY_KEY, DIRECT, OUTPUT_BY_KEY, PARAMETERS, TARGETS, band_gap
from src.physics import DERIVED
from src.uncertainty import DEFAULT_LEVEL
from src.validation import EXPLORATORY, IN_DOMAIN

BADGE = {0: ("green", ":material/check_circle:"), 1: ("orange", ":material/warning:"), 2: ("red", ":material/block:")}


def collection():
    return st.session_state.setdefault("collection", {})


def add(*configs):
    """Equal inputs have the same identifier, so a configuration cannot be added twice."""
    store, new = collection(), 0
    for c in configs:
        if c.id not in store:
            store[c.id] = c
            new += 1
    old = len(configs) - new
    st.toast(f"{new} added to the SCAPS collection" + (f", {old} already there" if old else ""), icon=":material/playlist_add_check:")


def domain_badge(result):
    color, icon = BADGE[result.domain]
    st.badge(result.domain_text, icon=icon, color=color)
    if result.reasons:
        st.markdown("\n".join(f"- {r}" for r in result.reasons))
    elif result.isolation < 0.05:
        st.caption("All inputs are inside their trained ranges, but this combination lies in a sparse corner: 95% of the training simulations have a closer neighbour.")


def outputs_html(result, picked=()):
    cells = []
    for o in TARGETS:
        s, lo, hi = result.interval(o.key)
        note = f"{DEFAULT_LEVEL:.0%} interval {output(lo, o)} to {output(hi, o)}" if s is not None else "Uncertainty unavailable"
        cells.append(f'<div class="output{" picked" if o.key in picked else ""}"><dt>{o.symbol}</dt><dd>{output(result.outputs[o.key], o)}<small>{"%" if o.unit == "%" else " " + o.unit}</small></dd><dd class="err">{note}</dd></div>')
    return f'<dl class="outputs">{"".join(cells)}</dl>'


def pce_check(result):
    return (f'<p class="check">PCE is rebuilt from Voc × Jsc × FF. Predicted directly: <b>{result.outputs[DIRECT]:.2f}%</b>. Difference: {result.consistency:.2f} points '
            "(a consistency check, not an uncertainty).</p>")


@st.dialog("Configuration details and export", width="large", on_dismiss="rerun")
def dialog(config, model, units, key):
    """The same inspector in a window of its own, for cards that are too narrow for it."""
    show(config, model, units, key)


def details(result, units):
    """Inputs, derived quantities and physical checks."""
    x = result.config.inputs
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Inputs**")
        st.html(ui.inputs_list(units, x).replace('class="inputs"', 'class="inputs one"'))
        st.caption(f"Band gap calculated from the composition: {band_gap(x['Se_x']):.3f} eV.")
    with right:
        st.markdown("**Derived quantities**")
        st.html('<dl class="inputs one">' + "".join(f"<div><dt>{name}</dt><dd>{with_unit(float(result.derived[k]), unit or 'ratio')}</dd></div>" for k, (name, unit, _) in DERIVED.items()) + "</dl>")
        st.caption("Calculated with the equations of the SCAPS models behind the training data. They are not extra inputs.")
    st.markdown("**Checks**\n" + "\n".join(f"- {'Passed' if ok else '**Failed**'}: {t}" for t, ok in result.checks))
    st.caption(f"Distance to the nearest training simulation: {result.distance:.2f} in the scaled input space. {result.isolation:.0%} of the training simulations are at least that far from their own nearest neighbour. "
               "This describes how well the region is covered. It is not a probability.")


def package_button(results, name, label="Download SCAPS package (.zip)", key="scaps"):
    """Download for one or several evaluated configurations. Extrapolated ones need a confirmation."""
    outside = [r for r in results if r.domain != IN_DOMAIN]
    allowed = True
    if outside:
        kind = "exploratory" if all(r.domain == EXPLORATORY for r in outside) else "outside the supported domain"
        allowed = st.checkbox(f"{'This configuration is' if len(results) == 1 else f'{len(outside)} of them are'} {kind}. I want the SCAPS files anyway.", key=f"ack_{key}")
    st.download_button(label, lambda: scaps_export.package([(r.config, r) for r in results])[0], f"solvanta_scaps_{name}.zip", "application/zip", on_click="ignore", disabled=not allowed or not results,
                       key=f"zip_{key}", icon=":material/folder_zip:")


def actions(result, key):
    with st.container(horizontal=True, vertical_alignment="center", key=f"actions_{key}"):
        st.button("Add to SCAPS collection", key=f"add_{key}", on_click=add, args=(result.config,), icon=":material/playlist_add:", disabled=result.config.id in collection())
        problems = result.export_problems
        if problems or not scaps_export.available():
            st.caption("No SCAPS model can be written: " + " ".join(problems or ["the SCAPS template is missing."]))
        else:
            package_button([result], result.config.id, key=key)
        st.download_button("All values (JSON)", lambda: facts_json(result), f"solvanta_{result.config.id}.json", "application/json", on_click="ignore", key=f"json_{key}", type="tertiary")
    st.caption("Copy the `.abs` file into the `absorption` folder of SCAPS **before** you load the `.def` file. Without it, SCAPS continues with another absorption and the result is wrong. This package was checked for structure, not run in SCAPS.")


def inspect(run, model, configs, key, title="Inspect and export a configuration", expanded=False):
    """configs: {label: Configuration}. A selection if there are several, then the details and the export. Calculated only when opened."""
    box = st.expander(title, expanded=expanded, on_change="rerun", key=f"inspect_{key}")
    if not box.open:
        return
    with box:
        labels = list(configs)
        label = labels[0] if len(labels) == 1 else st.selectbox("Configuration", labels, key=f"which_{key}")
        show(configs.get(label) or configs[labels[0]], model, ui.units(run) if run else {p.key: p.unit for p in PARAMETERS}, key)


def show(config, model, units, key, picked=()):
    result = evaluate(config, model)
    st.markdown(f"**{config.name}** (`{config.id}`)  \nFrom: {config.origin}" + (". Predicted again at this point." if config.evaluated_again else ""))
    domain_badge(result)
    st.html(outputs_html(result, picked))
    st.html(pce_check(result))
    actions(result, key)
    details(result, units)
    return result


def difference_table(results, units, reference=0):
    """Inputs and outputs of several configurations, with the change from one of them."""
    first = results[reference]
    rows = [(["Inputs", *[""] * len(results)], "section")]
    for p in PARAMETERS:
        u, base = units[p.key], first.config.inputs[p.key]
        cells = [(number(p.from_model(r.config.inputs[p.key], u)), "" if r is first or abs(r.config.inputs[p.key] - base) <= 1e-9 * max(1, abs(base)) else "changed") for r in results]
        rows.append(([BY_KEY[p.key].name + ("" if u in ("fraction", "ratio") else f" ({u})"), *cells], ""))
    rows.append((["Predicted outputs", *[""] * len(results)], "section"))
    for o in (*TARGETS, OUTPUT_BY_KEY[DIRECT]):
        rows.append(([f"{o.symbol} ({o.unit})", *(output(r.outputs[o.key], o) + ("" if r is first else f" ({r.outputs[o.key] - first.outputs[o.key]:+.{o.decimals}f})") for r in results)], ""))
    rows.append((["Prediction domain", *(r.domain_text.split(",")[0] for r in results)], ""))
    ui.html_table(["", *(r.config.name for r in results)], rows, "results wide")
    st.caption(f"In brackets: change from {first.config.name}. Bold inputs differ from it. PCE is the rebuilt value.")


