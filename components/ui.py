"""Small building blocks shared by all views."""
import re
from html import escape as html_escape

import streamlit as st

from src import charts, films
from src.alternatives import choices
from src.analysis import centre
from src.formatting import number, output
from src.parameters import BY_KEY, OUTPUT_BY_KEY, PARAMETERS, TARGETS

ALL = "All four"
SYMBOLS = {o.symbol: o.key for o in TARGETS}


def minus(text):
    """A real minus sign in front of numbers. Film names such as C-103 stay as they are."""
    return re.sub(r"(?<![\w.])-(?=\d)", "−", str(text))


def html_table(head, body, css="results"):
    """body: rows of (cells, row class). A cell is text or (text, class). The first cell can be (text, tag, [notes])."""
    escape = lambda text: html_escape(minus(text))
    cell = lambda c, tag="td": f'<{tag}{" class=" + chr(34) + c[1] + chr(34) if isinstance(c, tuple) else ""}>{escape(str(c[0] if isinstance(c, tuple) else c))}</{tag}>'
    first = lambda c: f'<b>{escape(c[0])}</b>{f"<i>{escape(c[1])}</i>" if c[1] else ""}{"".join(f"<small>{escape(n)}</small>" for n in c[2])}' if isinstance(c, tuple) else escape(str(c))
    rows = "".join(f'<tr class="{k}"><th scope="row">{first(r[0])}</th>{"".join(cell(c) for c in r[1:])}</tr>' for r, k in body)
    st.html(f'<div class="scroll"><table class="{css}"><thead><tr>{"".join(f"<th scope=col>{escape(h)}</th>" for h in head)}</tr></thead><tbody>{rows}</tbody></table></div>')


def small(text):
    """First letter in lower case, for the middle of a sentence."""
    return text[0].lower() + text[1:]


def units(run):
    return {k: run.settings.unit(k) for k in BY_KEY}


def key(run, name):
    """Widget key that belongs to one study: a new study starts with fresh controls."""
    return f"{name}_{run.id}"


def pick_output(run, name, every=False, default=None):
    """One of the four outputs, or all of them."""
    options = ([ALL] if every else []) + list(SYMBOLS)[::-1]
    chosen = st.segmented_control("Output", options, default=default or options[0], key=key(run, name), required=True, persist_state="session")
    return [o.key for o in TARGETS] if chosen == ALL else [SYMBOLS[chosen]]


def choose(run, label, options, name, form=str, index=0, **more):
    return st.selectbox(label, options, index=index, format_func=form, key=key(run, name), persist_state="session", **more)


def switch(run, label, options, name, default=None, **more):
    return st.segmented_control(label, options, default=default or options[0], key=key(run, name), required=True, persist_state="session", **more)


def observations(lines):
    lines = [x for x in lines if x]
    if lines:
        st.markdown("**In this study**\n" + "\n".join(f"- {minus(x)}" for x in lines))


def reading(text):
    st.markdown(f"**Possible physical reading.** {text} This is an interpretation, not a result of the analysis.")


def figure(chart, name, alt, read, table=None, select=None):
    """A chart with its explanation and its downloads. name: file name without ending. select: key of a clickable chart; then the event is returned."""
    extra = {"on_select": "rerun", "key": select} if select else {}
    event = st.altair_chart(chart, theme=None, width="stretch", alt=alt, **extra)
    with st.container(horizontal=True, key=f"tools_{name}"):
        with st.popover("How to read this", type="tertiary"):
            st.markdown(read)
        _downloads(name, table, chart)
    return event


def _downloads(name, table, chart=None, other=None):
    with st.popover("Download", type="tertiary"):
        if table is not None:
            st.download_button("Numbers (CSV)", lambda: table.to_csv(index=False, lineterminator="\n").encode("utf-8-sig"), f"solvanta_{name}.csv", "text/csv", on_click="ignore", key=f"csv_{name}")
        if chart is not None:
            st.download_button("Figure (PNG, 300 dpi)", lambda: charts.picture(chart), f"solvanta_{name}.png", "image/png", on_click="ignore", key=f"png_{name}")
            st.download_button("Figure (SVG)", lambda: charts.picture(chart, "svg"), f"solvanta_{name}.svg", "image/svg+xml", on_click="ignore", key=f"svg_{name}")
        if other:
            st.caption(other)


def plotly_figure(chart, name, alt, read, table=None):
    st.plotly_chart(chart, theme=None, width="stretch", key=f"plot_{name}", alt=alt,
                    config={"displaylogo": False, "toImageButtonOptions": {"format": "svg", "filename": f"solvanta_{name}"}, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
    with st.container(horizontal=True, key=f"tools_{name}"):
        with st.popover("How to read this", type="tertiary"):
            st.markdown(read)
        _downloads(name, table, other="The camera button in the chart saves the figure as SVG.")


def panels(outputs, draw):
    """One chart per output: side by side in two columns, or one in full width."""
    if len(outputs) == 1:
        draw(outputs[0], 380)
        return
    for pair in (outputs[:2], outputs[2:]):
        for column, o in zip(st.columns(2, gap="large"), pair):
            with column:
                st.markdown(f"**{OUTPUT_BY_KEY[o].name}**")
                draw(o, 250)


def references(run):
    """{label: (table with one configuration, origin)}: configurations that can be held while one or two inputs change."""
    found = {"Centre of your ranges": centre(run)}
    for c in choices(run):
        found[f"{c.title} (candidate {c.row + 1:,})"] = run.inputs.iloc[[c.row]].reset_index(drop=True)
    middle = centre(run).iloc[0].to_dict()
    for f in films.FILMS:
        found[f"Film {f.name}, other inputs at the centre of your ranges"] = films.preset(f, middle)
    for f in films.FILMS:
        found[f"Film {f.name}, conditions of the SCAPS series"] = films.preset(f, films.scaps_condition(f))
    return found


def pick_reference(run, name, title="Configuration that is held"):
    options = references(run)
    extra = "A candidate by its number"
    label = choose(run, title, [*options, extra], name)
    if label == extra:
        n = st.number_input("Candidate number", 1, len(run.inputs), 1, key=key(run, name + "_number"), persist_state="session")
        return f"Candidate {n:,}", run.inputs.iloc[[n - 1]].reset_index(drop=True)
    return label, options[label]


def inputs_list(run_units, x):
    """The 12 inputs as a definition list, in the chosen units."""
    from src.formatting import with_unit
    return '<dl class="inputs">' + "".join(f"<div><dt>{p.name}</dt><dd>{with_unit(p.from_model(x[p.key], run_units[p.key]), run_units[p.key])}</dd></div>" for p in PARAMETERS) + "</dl>"


def value(v, key, digits=None):
    o = OUTPUT_BY_KEY[key]
    return output(v, o) if digits is None else f"{v:.{digits}f}"


def percent(v):
    return f"{number(v, 2)}%" if abs(v) < 1 else f"{v:.0f}%"
