"""Results, first part: the best candidates, why they were selected and what they give up."""
import streamlit as st

from components import graphics, inspector, ui
from src import charts, exporting
from src.alternatives import (MODERATE, SLIGHT, STRONG, Change, changes, choices, designs, no_trades, reference_row, shown_outputs, trades,
                              usefulness)
from src.configuration import evaluate, from_candidate
from src.formatting import number, output, with_unit
from src.optimisation import ALTERNATIVE_FLOOR, ALTERNATIVES, COMMON_WITHIN
from src.parameters import BY_KEY, OUTPUT_BY_KEY, PARAMETERS, REBUILT
from src.validation import DOMAIN

CLOUD = 2_000           # grey points in the chart
MAXIMUM = {"Voc": "Maximum voltage", "Jsc": "Maximum current density", "FF": "Maximum fill factor", "PCE": "Maximum efficiency", "Direct PCE": "Maximum efficiency"}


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
        _designs(run)
        _alternatives(run)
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


def _config(run, choice):
    return from_candidate(run, choice.row, choice.title, "Recommended candidate")


def _role(role, note):
    """A role as an optimisation objective in words."""
    if role == "Best balance":
        return "Best overall (best balance)", note
    symbol = role.removeprefix("Best ")
    return f"{MAXIMUM[symbol]} ({symbol})" if symbol in MAXIMUM else role, note


def _designs(run):
    """One row for each configuration that is the best in something."""
    st.subheader("Objective-specific best designs", anchor=False)
    reference, outputs, body = reference_row(run), shown_outputs(run), []
    for c in designs(run):
        (title, note), *more = [_role(*r) for r in c.roles]
        notes = ([note[0].upper() + note[1:]] if note else []) + [f"Also {ui.small(t)}" + (f": {n}" if n else "") for t, n in more]
        y, best = run.outputs.iloc[c.row], [k for k, r in run.optimum.best.items() if r == c.row]
        body.append(([(title, "Reference" if c.row == reference else "", notes), *((output(y[o.key], o), "peak" if o.key in best else "") for o in outputs),
                      f"{c.row + 1:,}", DOMAIN[run.domain[c.row]].split(",")[0]], ""))
    ui.html_table(["Optimization objective", *(f"{o.symbol} ({o.unit})" for o in outputs), "Candidate", "Domain"], body, "results designs")
    st.markdown("Each design represents the best-performing evaluated configuration for a particular optimization objective. Maximizing one photovoltaic output may reduce other outputs and overall efficiency.")
    st.caption(f"Bold green: the highest value found for a selected objective. Efficiency: {_metric(run)}. These are the best of the evaluated candidates, not proven optima.")
    with st.expander("Why each design was selected"):
        st.html('<ul class="alts">' + "".join(f"<li><b>{c.title}</b><span>{c.why} {'' if c.row == reference else exporting.trade_off(run, c.row)} {'It is Pareto-optimal.' if c.pareto else 'It is not Pareto-optimal for your objectives.'}</span></li>" for c in designs(run)) + "</ul>")
        st.markdown(f"""**The rules**
- **Best balance:** the candidate whose largest shortfall from the individual maxima is smallest, in percent of each maximum. No weights. Ties: the smaller sum of shortfalls.
- **Best Voc, Jsc, FF, PCE:** the highest single prediction, for each selected objective.
- **Most conservative:** the highest lower bound of the 90% prediction interval against SCAPS.
- **Most tolerant:** the highest 10th percentile when all variable inputs deviate together by up to 10% of their range. Checked for the 100 best candidates and the 50 best Pareto candidates.

If one candidate has several roles, it is listed once with all of them. Common high-performing means at least {100 - COMMON_WITHIN:.0f}% of every individual maximum.""")
    inspector.inspect(run, run.model, {f"{c.title} (candidate {c.row + 1:,})": _config(run, c) for c in designs(run)}, f"recommended_{run.id}", "Inspect and export one of these designs")


def _metric(run):
    return "PCE rebuilt from Voc × Jsc × FF" if run.settings.efficiency == REBUILT else "directly predicted PCE, as you selected"


def _changes(title, css, items):
    lines = "".join(f"<li><span><b>{c.signed}</b> {c.unit}</span>{'<small>less than the typical model error</small>' if c.errors < 1 else ''}</li>" for c in items)
    return f'<div class="{css}"><h5>{title}</h5><ul>{lines or "<li>None</li>"}</ul></div>'


def _card(run, c):
    change, efficiency = changes(run, c.row), OUTPUT_BY_KEY[run.settings.efficiency]
    same = [x.out.symbol for x in change if x.kind == "same"]
    domain = run.domain[c.row]
    with st.container(border=True, height="stretch", key=f"alternative_{c.brief[-1]}"):
        st.html(f"""<div class="trade"><p class="who">{c.brief} · Candidate {c.row + 1:,} · <span class="{'' if domain == 0 else 'flag'}">{DOMAIN[domain]}</span></p>
<h4>{c.text}</h4><p class="pce"><b>{output(run.outputs[efficiency.key].iloc[c.row], efficiency)}%</b> {efficiency.symbol}</p>
<div class="both">{_changes("Performance gains", "gain", [x for x in change if x.kind == "gain"])}{_changes("Performance sacrifices", "loss", [x for x in change if x.kind == "loss"])}</div>
{f'<p class="same">Unchanged at the displayed precision: {", ".join(same)}</p>' if same else ""}<p class="use">{usefulness(run, c.row)}</p></div>""")
        with st.container(horizontal=True):
            config = _config(run, c)
            if st.button("Details and export", key=ui.key(run, f"open_{c.row}"), icon=":material/open_in_full:"):
                inspector.dialog(config, run.model, ui.units(run), f"alternative_{c.row}_{run.id}")
            st.button("Add to SCAPS collection", key=ui.key(run, f"collect_{c.row}"), on_click=inspector.add, args=(config,), icon=":material/playlist_add:", type="tertiary", disabled=config.id in inspector.collection())


def _alternatives(run):
    """Cards for the candidates that gain in one output and lose in another."""
    st.subheader("Alternative designs: gains and sacrifices", anchor=False)
    found = trades(run)
    if not found:
        st.info(no_trades(run))
        return
    row, efficiency = reference_row(run), OUTPUT_BY_KEY[run.settings.efficiency]
    st.markdown(f"Every gain and sacrifice is the difference from the reference: **best balance, candidate {row + 1:,}, {output(run.outputs[efficiency.key].iloc[row], efficiency)}% {efficiency.symbol}**.")
    with st.container(key="alternatives"):
        for c in found:
            _card(run, c)
    errors = ", ".join(f"{o.symbol} {Change(o, o.typical_error, 0).amount} {Change(o, 0, 0).unit.removesuffix(' ' + o.symbol).replace(o.symbol + ' ', '')}" for o in shown_outputs(run))
    st.caption(f"Efficiency: {_metric(run)}. Differences come from unrounded predictions, so the last digit can differ from the rounded tables. Typical model errors: {errors}. A gain above them is not proof of a real improvement: compare the 90% intervals under **Details and export**.")
    with st.popover("How alternatives are selected and named", type="tertiary"):
        st.markdown(f"""- **Selection:** Pareto-optimal candidates that gain more than the typical model error in a selected output and give up at most {ALTERNATIVE_FLOOR:.0f}%. They are chosen one after the other, each time the one that differs most from all shown before. At most {ALTERNATIVES}, fewer if fewer exist.
- **Title:** the largest gains in units of the typical model error, then the largest loss in percent of the reference.
- **Moderately higher:** the gain is below {MODERATE:g} typical model errors. **Slightly reduced:** a loss below {SLIGHT:g}%. **Strongly reduced:** a loss of {STRONG:g}% or more.
- **Unchanged:** the difference is zero at the precision of the result table (1 mV, 0.01 mA/cm², 0.1 points FF, 0.01 points PCE).""")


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
    st.button("Add all recommended candidates to the SCAPS collection", key=ui.key(run, "add_all"), icon=":material/playlist_add:", on_click=inspector.add, args=tuple(_config(run, c) for c in items))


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
