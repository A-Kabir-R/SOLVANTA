"""The window that explains how a recommendation was selected. All text and numbers come from src/explain.py."""
import streamlit as st

from components import ui
from src import explain, explain_export


@st.dialog("How was this selected?", width="large")
def window(run, key):
    e = explain.explain(run, key)
    st.subheader(e.name + (f": candidate {e.row + 1:,}" if e.row is not None else ""), anchor=False)
    st.markdown(f"**What it means.** {e.meaning}\n\n**Why it is useful.** {e.useful}\n\n**Why this result.** {ui.minus(e.result)}")
    box = st.expander("Detailed calculation, step by step", on_change="rerun", key=ui.key(run, f"steps_{key}"))
    if box.open:
        with box:
            _details(run, e)
    with st.container(horizontal=True):
        name, _ = explain.ranking(run, key)
        st.download_button("Ranking and scores (CSV)", lambda: explain_export.ranking_csv(run, key), f"solvanta_{run.id}_{name}.csv", "text/csv", on_click="ignore", key=ui.key(run, f"rank_{key}"), icon=":material/download:")
        st.download_button("All explanations (PDF)", lambda: explain_export.selection_pdf(run), f"solvanta_{run.id}_selection.pdf", "application/pdf", on_click="ignore", key=ui.key(run, f"why_pdf_{key}"), type="tertiary")
        st.download_button("All explanations (JSON)", lambda: explain_export.selection_json(run), f"solvanta_{run.id}_selection.json", "application/json", on_click="ignore", key=ui.key(run, f"why_json_{key}"), type="tertiary")


def _details(run, e):
    st.markdown("**What is considered**\n" + "\n".join(f"- {c}" for c in e.considered))
    for n, (title, parts) in enumerate(e.steps, 1):
        st.markdown(f"#### Step {n}: {title}")
        for part in parts:
            _part(run, part)
    st.markdown("**Limits**\n" + "\n".join(f"- {x}" for x in e.limits))


def _part(run, part):
    if isinstance(part, explain.Equation):
        st.latex(part.latex)
    elif isinstance(part, explain.Table):
        ui.html_table(part.head, [(row, "chosen" if i in part.marked else "") for i, row in enumerate(part.rows)], "results calc")
        if part.note:
            st.caption(part.note)
    elif isinstance(part, explain.Flow):
        st.html('<ol class="stages">' + "".join(f"<li><b>{left:,}</b><span>{name}</span>{f'<em>{out:,} excluded: {why}</em>' if out else ''}</li>" for name, left, out, why in part.stages) + "</ol>")
    elif isinstance(part, explain.Chart):
        ui.figure(part.draw(), f"{part.name}_{run.id}", part.alt, part.read, part.table)
    else:
        st.markdown(part)


def button(run, key, label=None, first=False):
    """A name with an information sign. Pointing at it shows the definition, a click or tap opens the calculation."""
    name, _, definition = explain.strategies(run)[key]
    if st.button(f"**{label or name}**" if first else label or name, key=ui.key(run, f"why_{key}"), icon=":material/info:", icon_position="right", type="tertiary", help=f"{definition} Select it to see the calculation."):
        window(run, key)
