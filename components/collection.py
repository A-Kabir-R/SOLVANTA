"""The SCAPS collection: configurations from any view, kept while you explore, compared and downloaded together."""
import streamlit as st

from components import inspector, ui
from src import scaps_export
from src.configuration import evaluate
from src.formatting import output
from src.parameters import PARAMETERS, TARGETS

MODEL_UNITS = {p.key: p.unit for p in PARAMETERS}


def _rename(i):
    store = inspector.collection()
    store[i] = store[i].renamed(st.session_state[f"name_{i}"])


def collection_page(model):
    st.title("SCAPS Collection", anchor=False)
    st.markdown("Collect configurations from every view and download their SCAPS-1D models together. Each package holds the cell model (.def), its absorption file (.abs), all inputs, the predictions and a manifest with checksums.")
    store = inspector.collection()
    if not store:
        st.info("The collection is empty. Use **Add to SCAPS collection** in any view: a recommended candidate, a point of a curve or map, a film, or a single prediction.")
    else:
        results = {i: evaluate(c, model) for i, c in store.items()}
        _list(results)
        _compare(results)
        _download(results)
    _guide()


def _list(results):
    st.subheader(f"{len(results)} configuration{'s' if len(results) > 1 else ''}", anchor=False)
    for i, r in results.items():
        with st.container(border=True, key=f"item_{i}"):
            name, values, remove = st.columns([2.2, 3.2, 0.8], vertical_alignment="center")
            with name:
                st.text_input("Name", value=r.config.name, key=f"name_{i}", on_change=_rename, args=(i,), label_visibility="collapsed")
                st.caption(f"`{i}` from {r.config.origin}")
            with values:
                st.markdown(", ".join(f"{o.symbol} {output(r.outputs[o.key], o)}{'%' if o.unit == '%' else ' ' + o.unit}" for o in TARGETS))
                inspector.domain_badge(r) if r.domain else st.caption(r.domain_text + (". " + " ".join(r.export_problems) if r.export_problems else ""))
            remove.button("Remove", key=f"remove_{i}", on_click=lambda i=i: inspector.collection().pop(i, None), type="tertiary")
    st.button("Remove all", on_click=lambda: inspector.collection().clear(), key="clear_collection", type="tertiary")


def _compare(results):
    ids = list(results)
    with st.expander("Compare side by side", expanded=1 < len(ids) <= 5):
        chosen = st.multiselect("Configurations", ids, default=ids[:5], format_func=lambda i: f"{results[i].config.name} ({i})", key="compare_collection")
        if chosen:
            inspector.difference_table([results[i] for i in chosen], MODEL_UNITS)


def _download(results):
    st.subheader("Download", anchor=False)
    good = [r for r in results.values() if not r.export_problems]
    bad = [r for r in results.values() if r.export_problems]
    if bad:
        st.warning("No SCAPS model can be written for " + ", ".join(f"{r.config.name} ({' '.join(r.export_problems)})" for r in bad) + " Their inputs and predictions are still included as tables.")
    if not scaps_export.available():
        st.info("The SCAPS template is missing in assets/scaps, so the packages contain tables only.")
    inspector.package_button(good + bad, f"collection_{len(results)}", f"Download all {len(results)} (.zip)" if len(results) > 1 else "Download SCAPS package (.zip)", "collection")
    ui.html_table(["Status", "State"], [([s, text], "") for s, text in (("Generated", "yes, when you download"), ("Structurally checked", "yes: layers, units, references, derived quantities, read back from the file"),
                                                                     ("Loaded in SCAPS", "no"), ("Simulated in SCAPS", "no"), ("Experimentally validated", "no"))])


def _guide():
    with st.expander("How to use the files in SCAPS"):
        st.markdown("""1. Unzip the package. Use SCAPS 3.3.09 or a compatible version.
2. Copy its folders `def`, `absorption` and `script` into your SCAPS folder, where folders with the same names exist. Do not rename the files.
3. In SCAPS, open **Set problem**, then **Load**, and choose the `.def` file. Check thickness, band gap and absorption file of the CdSeTe layer.
4. Use the AM1.5G 1 sun spectrum at 300 K, as in the training data. The front transmission is already in the `.def` file: do not enter it again as a filter.
5. Run the I-V calculation and compare Voc, Jsc, FF and efficiency with `predictions.csv`.

**The `.abs` file has to be in the SCAPS folder first.** SCAPS looks for it only in its own folder `absorption`. If it is missing, SCAPS reports *absorption file not found; absorption set to internal SCAPS model* and continues. The result then looks normal but belongs to another cell.

The files are checked for structure when you download them. One package was also loaded and run in SCAPS 3.3.09 (2 January 2027): all values arrived correctly, and SCAPS gave 23.5% PCE against 22.9% predicted, inside the 90% interval.""")
