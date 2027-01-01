"""Results, first part: the best candidates, why they were selected and what they give up."""
import streamlit as st

from components import graphics, inspector, ui
from src import charts, exporting
from src.alternatives import choices, reference_row
from src.configuration import evaluate, from_candidate
from src.formatting import number, output, with_unit
from src.optimisation import COMMON_WITHIN
from src.parameters import BY_KEY, OUTPUT_BY_KEY, PARAMETERS, TARGETS
from src.validation import DOMAIN

CLOUD = 2_000           # grey points in the chart


def verdict(run):
    headline, explanation = exporting.verdict(run)
    with st.container(key="verdict"):
        st.header(headline, anchor=False)
        st.markdown(explanation)
    warned = run.settings.warnings()
    if warned:
        exploratory, unsupported = int((run.domain == 1).sum()), int((run.domain == 2).sum())
        action = "The exploratory ones may be recommended, because you accepted it." if run.settings.allow_extrapolation else "They are in the full download but are not recommended."
        st.warning(f"**Extrapolation risk.** {exploratory + unsupported:,} of {len(run.inputs):,} candidates lie outside the trained ranges ({', '.join(BY_KEY[k].name.lower() for k in warned)}): "
                   f"{exploratory:,} exploratory, {unsupported:,} unsupported. {action} Unsupported candidates are never recommended.")


def overview(run):
    verdict(run)
    if run.optimum is not None:
        _main_card(run)
        _why(run)
        if run.optimum.balanced is not None:
            _trade_offs(run)
        _comparison(run)
    _summary(run)


def _main_card(run):
    o, row = run.optimum, reference_row(run)
    title = "Best balance" if o.balanced is not None else f"Best {OUTPUT_BY_KEY[o.objectives[0]].symbol}"
    if o.balanced is not None and o.common_exists:
        title = "Common high-performing configuration"
    config = from_candidate(run, row, title)
    result = run.remember(("evaluated", row), lambda: evaluate(config, run.model))
    with st.container(border=True, key="main_card"):
        st.subheader(title, anchor=False)
        st.caption(f"Machine-learning prediction for candidate {row + 1:,} of {len(run.inputs):,}")
        inspector.domain_badge(result)
        st.html(inspector.outputs_html(result, run.settings.objectives))
        st.html(inspector.pce_check(result))
        picture, values = st.columns([1, 2.3], gap="large", vertical_alignment="center")
        with picture:
            p, unit = BY_KEY["Thickness_um"], run.settings.unit("Thickness_um")
            t = float(run.inputs.Thickness_um.iloc[row])
            graphics.cell_to_scale(t, with_unit(p.from_model(t, unit), unit))
        values.html(ui.inputs_list(ui.units(run), run.inputs.iloc[row]))
        inspector.actions(result, f"main_{run.id}")


def _why(run):
    st.subheader("Recommended candidates and why", anchor=False)
    st.markdown("Each one is the best of the evaluated candidates for its role. They are not proven optima: more candidates or narrower ranges can find better ones.")
    reference, body = reference_row(run), []
    for c in choices(run):
        y = run.outputs.iloc[c.row]
        delta = y[run.settings.efficiency] - run.outputs[run.settings.efficiency].iloc[reference]
        best = [k for k, r in run.optimum.best.items() if r == c.row]
        body.append(([c.title, *((output(y[o.key], o), "peak" if o.key in best else "") for o in TARGETS), "reference" if c.row == reference else f"{delta:+.2f}".replace("-", "−"), f"{c.row + 1:,}", DOMAIN[run.domain[c.row]].split(",")[0]], ""))
    ui.html_table(["Role", *(f"{o.symbol} ({o.unit})" for o in TARGETS), "ΔPCE (points)", "Candidate", "Domain"], body)
    with st.expander("Reasons and trade-offs", expanded=True):
        st.html('<ul class="alts">' + "".join(f"<li><b>{c.title}</b><span>{c.why} {'' if c.row == reference else exporting.trade_off(run, c.row)} {'' if c.why.startswith('Pareto') else 'It is Pareto-optimal.' if c.pareto else 'It is not Pareto-optimal for your objectives.'}</span></li>" for c in choices(run)) + "</ul>")
    with st.popover("How they are selected", type="tertiary"):
        st.markdown(f"""- **Best balance:** the candidate whose largest shortfall from the individual maxima is smallest, in percent of each maximum. No weights. Ties: the smaller sum of shortfalls.
- **Best Voc, Jsc, FF, PCE:** the highest single prediction, for each selected objective.
- **Most conservative:** the highest lower bound of the 90% prediction interval against SCAPS.
- **Most tolerant:** the highest 10th percentile when all variable inputs deviate together by up to 10% of their range. Checked for the 100 best candidates and the 50 best Pareto candidates.
- **Trade-off:** Pareto-optimal candidates that gain more than the typical model error and give up at most 25%. They are chosen one after the other, each time the one that differs most from all shown before. Fewer are listed if fewer exist.

If one candidate has several roles, it is listed once with all of them. Common high-performing means at least {100 - COMMON_WITHIN:.0f}% of every individual maximum.""")


def _trade_offs(run):
    o = run.optimum
    st.subheader("Which candidates trade one output for another?", anchor=False)
    many = "1 candidate is" if len(o.pareto) == 1 else f"{len(o.pareto):,} candidates are"
    st.markdown(f"{many} Pareto-optimal: no other candidate is at least as good in every selected objective and better in one. Moving between them always means giving something up.")
    x, y = o.objectives[:2]
    if len(o.objectives) > 2:
        pairs = [(a, b) for i, a in enumerate(o.objectives) for b in o.objectives[i + 1:]]
        x, y = ui.choose(run, "Outputs to compare", pairs, "pareto_pair", form=lambda q: f"{OUTPUT_BY_KEY[q[0]].symbol} and {OUTPUT_BY_KEY[q[1]].symbol}")
    named = {c.row: c.title for c in choices(run)}
    everything = {**{r: f"{t} (candidate {r + 1:,})" for r, t in named.items()}, **{int(r): f"Pareto candidate {r + 1:,}" for r in o.pareto if r not in named}}
    which, event = ui.key(run, "pareto_row"), ui.key(run, "pareto_chart")
    clicked = ((st.session_state.get(event) or {}).get("selection", {}).get("pick") or [{}])[0].get("Row")
    if clicked is not None and clicked != st.session_state.get("last_click") and int(clicked) in everything:
        st.session_state[which], st.session_state.last_click = int(clicked), clicked           # a click on a green point selects it below
    picked = st.session_state.get(which, -1)
    table = run.outputs.iloc[list(everything)].assign(Candidate=[r + 1 for r in everything], Name=list(everything.values()))
    ui.figure(charts.scatter(run, x, y, named, reference_row(run), CLOUD, picked), f"pareto_{x}_{y}", f"Predicted {OUTPUT_BY_KEY[y].name} against {OUTPUT_BY_KEY[x].name} with the Pareto-optimal candidates highlighted",
              f"Each point is one candidate. Green points are Pareto-optimal in **all** selected objectives, so they need not lie on the edge of this two-output view. Yellow is the reference, dark points are the recommended candidates. "
              f"Grey points: the first {CLOUD:,} candidates at most, the Pareto set uses all of them. Click a green point to select it below.", table, select=event)
    st.selectbox("Selected Pareto candidate", list(everything), format_func=everything.get, key=which)
    row = st.session_state[which]
    inspector.inspect(run, run.model, {everything[row]: from_candidate(run, row, everything[row], "Pareto set")}, f"pareto_{run.id}")


def _comparison(run):
    st.subheader("How do the recommended candidates differ?", anchor=False)
    items = choices(run)
    names = [c.title for c in items]
    table = exporting.comparison(run)
    shown = st.multiselect("Candidates side by side", names, default=names[:5], key=ui.key(run, "side_by_side"), persist_state="session") or names[:1]
    rows = {c.title: c.row for c in items}
    peak = {(OUTPUT_BY_KEY[k].symbol, r) for k, r in run.optimum.best.items()}
    body = [(["Inputs", ""] + [""] * len(shown), "section")]
    for i, line in enumerate(table[["Quantity", "Unit", *shown]].to_numpy().tolist()):
        if i == len(PARAMETERS):
            body.append((["Predicted outputs", ""] + [""] * len(shown), "section"))
        fixed = i < len(PARAMETERS) and PARAMETERS[i].key not in run.settings.variable
        symbol = line[0].removeprefix("Predicted ")
        body.append(([line[0], "fixed" if fixed and not line[1] else line[1] + (", fixed" if fixed else "")] + [(v, "peak") if (symbol, rows[n]) in peak else v for v, n in zip(line[2:], shown)], ""))
    ui.html_table(["Quantity", "Unit", *shown], body, "results wide")
    st.caption("Green: highest predicted value among all candidates considered. Units are the ones you selected.")
    inspector.inspect(run, run.model, {f"{c.title} (candidate {c.row + 1:,})": from_candidate(run, c.row, c.title, "Recommended candidate") for c in items}, f"recommended_{run.id}")
    st.button("Add all recommended candidates to the SCAPS collection", key=ui.key(run, "add_all"), icon=":material/playlist_add:", on_click=inspector.add, args=tuple(from_candidate(run, c.row, c.title, "Recommended candidate") for c in items))


def _summary(run):
    from html import escape
    st.subheader("Optimisation summary", anchor=False)
    facts = dict(exporting.summary_rows(run))
    big = [("Candidates requested", "requested"), ("Candidates generated", "generated"), ("Candidates evaluated", "evaluated"), ("Considered for recommendation", "considered")]
    st.html('<ol class="counts">' + "".join(f"<li><b>{facts.pop(k)}</b><span>{t}</span></li>" for k, t in big) + "</ol>")
    s, n = run.settings, len(run.inputs)
    dropped, outside = n - int(run.plausible.sum()), int((run.plausible & ~run.eligible).sum())
    reasons = [f"{dropped:,} failed a physical check, for example a predicted current of zero"] if dropped else []
    if outside:
        reasons.append(f"{outside:,} more lie outside the supported domain")
    if reasons:
        st.markdown(f"Not considered: {'; '.join(reasons)}. They stay in the full download, marked in their own columns.")
    st.html('<dl class="facts">' + "".join(f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in facts.items()) + "</dl>")
    with st.expander("Selected ranges and units"):
        warned, body = s.warnings(), []
        for p in PARAMETERS:
            lo, hi, unit = s.entered[p.key]
            status = ("Beyond the trained range", "flag") if p.key in warned else "Fixed" if lo == hi else "Inside"
            body.append(([p.name, with_unit(lo, unit), with_unit(hi, unit), f"{number(p.from_model(p.low, unit))} to {with_unit(p.from_model(p.high, unit), unit)}", status], ""))
        ui.html_table(["Input", "Minimum", "Maximum", "Trained range", "Status"], body)
