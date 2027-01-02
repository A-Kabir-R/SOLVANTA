"""Why each recommendation was selected: meaning, equations, the numbers of this study and the competing candidates.

Nothing is selected or predicted here. The numbers are the intermediate values that the selection itself kept (Optimum.record, conservative(), tolerant()),
so an explanation cannot disagree with the selection. The screen, the PDF and the JSON file all show the same Explanation objects.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import charts
from .alternatives import (COMPETITORS, MODERATE, SHORTLIST, SLIGHT, STRONG, changes, conservative, designs, main_metric, reference_row, shown_outputs, tolerant,
                           trades)
from .analysis import Unavailable
from .formatting import number, output, output_with_unit, with_unit
from .optimisation import ALTERNATIVE_FLOOR, ALTERNATIVES
from .parameters import BY_KEY, DIRECT, GAP, OUTPUT_BY_KEY, PARAMETERS, REBUILT
from .robust import TOLERANCE_PERCENTILE, TOLERANCE_STEP
from .uncertainty import DEFAULT_LEVEL, available, contributions, coverage, factor
from .validation import DOMAIN, physical_checks

NOT_GLOBAL = "This is the best of the evaluated candidates that may be recommended, not a proven optimum. More candidates, another seed or narrower ranges can find a better one."
MODEL_ONLY = "All values are machine-learning predictions of SCAPS-1D simulations, not measurements."


@dataclass
class Table:
    head: list
    rows: list                  # text cells
    marked: tuple = ()          # row numbers of the selected candidate
    note: str = ""


@dataclass
class Equation:
    latex: str
    text: str                   # the same for the PDF and JSON files


@dataclass
class Flow:
    """Selection stages: [(name, candidates left, excluded, why excluded)]"""
    stages: list


@dataclass
class Chart:
    name: str
    alt: str
    read: str
    table: pd.DataFrame
    draw: object                # function without arguments that returns the chart


@dataclass
class Explanation:
    key: str
    name: str
    row: int | None
    meaning: str
    useful: str
    result: str
    considered: list
    steps: list                 # [(title, [text, Table, Equation, Flow or Chart, ...])]
    limits: list
    numbers: dict = field(default_factory=dict)         # unrounded values for the JSON file


def _n(row):
    return f"candidate {row + 1:,}"


def _exact(v, out):
    """Two more digits than in the result table, for calculations that can be repeated by hand."""
    return f"{v:.{out.decimals + 2}f}"


def _value(v, out):
    return _exact(v, out) + ("%" if out.unit == "%" else f" {out.unit}")


def _list(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


# --- what was selected --------------------------------------------------------------------------------------------------------------------------------

def key_of(role):
    """Role of a candidate, as in src/alternatives.py -> key of its explanation."""
    fixed = {"Best balance": "balance", "Most conservative": "conservative", "Most tolerant": "tolerant"}
    return fixed.get(role) or "best:" + next(k for k, o in OUTPUT_BY_KEY.items() if f"Best {o.symbol}" == role)


def strategies(run):
    """{key: (name, row, definition in one sentence)} of every strategy that was used in this study."""
    if run.optimum is None:
        return {}
    metric, found = OUTPUT_BY_KEY[main_metric(run)], {}
    for c in designs(run):
        for role, _ in c.roles:
            key = key_of(role)
            found[key] = (role, c.row, {
                "balance": "Good in every selected output: its weakest one is as close as possible to the highest value found.",
                "conservative": f"The highest lower end of the {DEFAULT_LEVEL:.0%} prediction interval, not the highest prediction itself.",
                "tolerant": f"Keeps its {metric.symbol} best when all its inputs deviate together by up to {TOLERANCE_STEP:.0%} of their range."}.get(key) or f"The highest predicted {OUTPUT_BY_KEY[key[5:]].symbol} of all candidates considered.")
    order = ["balance", *(f"best:{o.key}" for o in shown_outputs(run)), "conservative", "tolerant"]
    found = {k: found[k] for k in order if k in found}
    if run.optimum.balanced is not None:
        found["pareto"] = ("Pareto-optimal candidates", None, "Candidates that no other candidate beats: whoever is better in one selected output is worse in another.")
        found["alternatives"] = ("Alternative designs", None, f"Up to {ALTERNATIVES} clearly different Pareto-optimal candidates that gain in one output and lose in another.")
    return found


def missing(run):
    """{strategy: why it could not be used in this study}"""
    if run.optimum is None:
        return {"Recommendations": "No candidate may be recommended."}
    found = {}
    if run.optimum.balanced is None:
        found["Best balance, Pareto set and alternatives"] = "They need at least two objectives."
    if not available(run.model):
        found["Most conservative"] = "The uncertainty of the predictions is not available in this installation."
    try:
        tolerant(run)
    except Unavailable as reason:
        found["Most tolerant"] = str(reason)
    return found


def explain(run, key):
    name, row, _ = strategies(run)[key]
    build = {"balance": _balance, "conservative": _conservative, "tolerant": _tolerant, "pareto": _pareto, "alternatives": _alternatives}.get(key) or (lambda r, c: _maximum(r, c, key[5:]))
    return run.remember(("explanation", key), lambda: build(run, row))


def _others(run, row, role):
    """The other roles of the same candidate."""
    roles = [r for c in designs(run) if c.row == row for r, _ in c.roles if r != role]
    return f"The same candidate is also: {_list([r[0].lower() + r[1:] for r in roles])}." if roles else "It has no other role in this study."


# --- shared steps ------------------------------------------------------------------------------------------------------------------------------------

def population(run):
    """Evaluated candidates, exclusions and the domain rule."""
    n, left, may = len(run.inputs), int(run.plausible.sum()), int(run.eligible.sum())
    parts = [Flow([("Evaluated", n, 0, ""), ("Physically plausible", left, n - left, "failed a physical check"), ("May be recommended", may, left - may, "outside the permitted prediction domain")])]
    failed = {k: int((~ok).sum()) for k, ok in run.remember("physical checks", lambda: physical_checks(run.inputs, run.outputs)).items()}
    if n > left:
        parts.append(Table(["Physical check", "Candidates that fail it"], [[k, f"{v:,}"] for k, v in failed.items() if v], note="One candidate can fail several checks."))
    allowed = "In domain and exploratory candidates, because you accepted extrapolation" if run.highest_domain else "Only candidates inside the trained ranges"
    parts.append(f"**Objectives of this study:** {_list([OUTPUT_BY_KEY[k].symbol for k in run.optimum.objectives])}. **Domain rule:** {allowed}. Unsupported candidates are never recommended.")
    return "Candidate population", parts


def _considered(run, outputs, criterion, ignored):
    return [f"**Outputs:** {outputs}", f"**Candidates:** {int(run.eligible.sum()):,} of {len(run.inputs):,} that pass the physical checks and the domain rule", f"**Criterion:** {criterion}", f"**Not considered:** {ignored}"]


# --- best balance ------------------------------------------------------------------------------------------------------------------------------------

def balance_ranking(run):
    """Every candidate that may be recommended with its shortfalls and its rank, best balance first. Unrounded."""
    r, o = run.optimum.record, run.optimum
    order = np.lexsort((r.total, r.worst))
    t = pd.DataFrame({"Rank": np.arange(1, len(order) + 1), "Candidate_number": r.rows[order] + 1})
    for name, values in (("", r.values), ("Normalised_pct_", 100 - r.gap), ("Shortfall_pct_", r.gap)):
        for j, k in enumerate(o.objectives):
            t[name + k] = values[order, j]
    return t.assign(Largest_shortfall_pct=r.worst[order], Sum_of_shortfalls_pct=r.total[order], Pareto_optimal=np.isin(r.rows[order], o.pareto))


def _balance(run, row):
    o, r = run.optimum, run.optimum.record
    outs, i = [OUTPUT_BY_KEY[k] for k in o.objectives], int(np.flatnonzero(r.rows == row)[0])
    v, gap, w = r.values[i], r.gap[i], int(r.gap[i].argmax())
    rank = run.remember("balance ranking", lambda: balance_ranking(run))
    table = rank.set_index("Candidate_number")
    second = rank.iloc[1] if len(rank) > 1 else None
    roles = {q: k for k, q in o.best.items()}
    near = [int(c) - 1 for c in rank.Candidate_number[:COMPETITORS]]
    compared = near + [q for q in dict.fromkeys(o.best.values()) if q not in near]

    def line(q):
        t = table.loc[q + 1]
        worst = outs[int(np.argmax([t[f"Shortfall_pct_{k}"] for k in o.objectives]))].symbol
        role = f"Highest {_list([OUTPUT_BY_KEY[k].symbol for k, x in o.best.items() if x == q])}. " if q in roles else ""
        why = "Selected: the smallest score" if q == row else f"Not selected: {t.Largest_shortfall_pct - r.worst[i]:.2f} higher, because of {worst}" if t.Largest_shortfall_pct > r.worst[i] else "Not selected: same score, larger sum"
        return [f"{int(t.Rank):,}", f"{q + 1:,}", *(f"{t[f'Normalised_pct_{k}']:.1f} ({t[f'Shortfall_pct_{k}']:.1f})" for k in o.objectives), f"{t.Largest_shortfall_pct:.2f}", role + why]
    bars = pd.DataFrame([{"Output": x.symbol, "Part": part, "Percent": p} for x, g in zip(outs, gap) for part, p in (("Reached", 100 - g), ("Shortfall", g))])
    scores = pd.DataFrame([{"Name": f"{q + 1:,}" + (f" (highest {_list([OUTPUT_BY_KEY[k].symbol for k, x in o.best.items() if x == q])})" if q in roles else ""), "Score": float(table.loc[q + 1].Largest_shortfall_pct), "Selected": q == row} for q in compared])
    ties = int(((r.worst == r.worst[i]) & (r.total == r.total[i])).sum())
    symbols = [x.symbol for x in outs]
    steps = [population(run),
        ("Highest value of each objective", [
            Table(["Output", "Highest value", "Unit", "Candidate"], [[x.name, _exact(t, x), x.unit, f"{o.best[x.key] + 1:,}"] for x, t in zip(outs, r.top)]),
            "The outputs have different units and sizes: a volt is a large step, a percent of fill factor a small one. Dividing each output by its own highest value makes them comparable."]),
        ("Normalised performance", [
            Equation(r"N_k = \frac{y_k}{\max_{i}\, y_{i,k}} \times 100", "N_k = y_k / max(y_k) x 100"),
            Table(["Output", "Calculation", "Normalised (%)"], [[x.symbol, f"{_exact(a, x)} / {_exact(t, x)} × 100", f"{100 - g:.2f}"] for x, a, t, g in zip(outs, v, r.top, gap)])]),
        ("Shortfall", [
            Equation(r"S_k = \frac{\max_{i}\, y_{i,k} - y_k}{\max_{i}\, y_{i,k}} \times 100 = 100 - N_k", "S_k = (max(y_k) - y_k) / max(y_k) x 100 = 100 - N_k"),
            Table(["Output", "Calculation", "Shortfall (%)"], [[x.symbol, f"({_exact(t, x)} − {_exact(a, x)}) / {_exact(t, x)} × 100", f"{g:.2f}"] for x, a, t, g in zip(outs, v, r.top, gap)], marked=(w,), note="Marked: the largest shortfall."),
            Chart("balance_shares", "Share of the highest value that the selected candidate reaches in each output", "Green: part of the highest value that this candidate reaches. Amber: what is missing. The longest amber part is the balance score.", bars, lambda: charts.reached(bars))]),
        ("Balance score", [
            Equation(r"B = \max_k S_k \qquad i^{*} = \arg\min_i B_i", "B = max(S_k); the candidate with the smallest B is selected"),
            f"B = max({', '.join(f'{g:.2f}' for g in gap)}) = **{r.worst[i]:.2f}%**, set by {outs[w].symbol}. No output has a weight. The selection is a minimax rule: it makes the worst case as small as possible."]),
        ("Comparison with other candidates", [
            Table(["Rank", "Candidate", *(f"{s}, % of highest (shortfall)" for s in symbols), "Score B", "Result"], [line(q) for q in compared], marked=tuple(n for n, q in enumerate(compared) if q == row), note=f"The {min(len(near), len(rank))} best ranks and the candidates with the highest single values. The complete ranking has {len(rank):,} candidates."),
            Chart("balance_scores", "Balance score of the selected candidate and its competitors", "Each bar is the largest shortfall of one candidate. Shorter is better.", scores, lambda: charts.scores(scores, "Largest shortfall (%)"))]),
        ("Final selection", [
            f"{_n(row).capitalize()} has the smallest score of all {len(rank):,} candidates, {r.worst[i]:.2f}%." + (f" The next one, candidate {int(second.Candidate_number):,}, has {second.Largest_shortfall_pct:.2f}%." if second is not None else ""),
            "**Ties:** the smaller sum of shortfalls wins, then the lower candidate number. " + ("No tie occurred." if ties == 1 else f"Here {ties} candidates are tied, so the lowest number was taken."), _others(run, row, "Best balance")])]
    errors = [x.typical_error / t * 100 if t > 0 else 0 for x, t in zip(outs, r.top)]
    limits = [NOT_GLOBAL, "The highest values come from the evaluated candidates. If a new study finds a higher one, all scores change.",
              f"A typical model error equals {min(errors):.1f} to {max(errors):.1f}% of the highest values, so candidates whose scores differ by less than that cannot be separated with certainty."]
    if {REBUILT, DIRECT} & set(o.objectives) and len(o.objectives) == 4:
        limits.append("PCE follows from Voc, Jsc and FF, so the four objectives are not independent.")
    return Explanation("balance", "Best balance", row,
        "One cell that is good in every selected output, instead of excellent in one and poor in another. For each candidate, SOLVANTA looks at its weakest output: how far is it below the highest value found? The candidate with the smallest distance wins.",
        "A working cell needs voltage, current and fill factor together. The rule uses no weights, so no hidden preference decides the result.",
        f"{_n(row).capitalize()} is at most {r.worst[i]:.1f}% below any highest value (in {outs[w].symbol})." + (f" The next-best candidate is {second.Largest_shortfall_pct:.1f}% below." if second is not None else ""),
        _considered(run, _list(symbols), "the largest relative shortfall, as small as possible", "weights, prediction uncertainty, tolerance to input deviations, cost"), steps, limits + [MODEL_ONLY],
        {"objectives": o.objectives, "highest_values": r.top.tolist(), "values": v.tolist(), "normalised_pct": (100 - gap).tolist(), "shortfall_pct": gap.tolist(), "score_pct": float(r.worst[i]), "sum_of_shortfalls_pct": float(r.total[i]), "ranked_candidates": len(rank)})


# --- highest single output ---------------------------------------------------------------------------------------------------------------------------

def _maximum(run, row, key):
    o, r, out = run.optimum, run.optimum.record, OUTPUT_BY_KEY[key]
    value = r.values[:, o.objectives.index(key)]
    order = np.argsort(-value, kind="stable")[:COMPETITORS]
    best, ties = float(value[order[0]]), int((value == value[order[0]]).sum())
    near = int((best - value < out.typical_error).sum()) - 1
    Y, shown = run.outputs, shown_outputs(run)
    highest = {x.key: Y[x.key].to_numpy()[r.rows].max() for x in shown}
    how = {REBUILT: "PCE is rebuilt from the predicted Voc, Jsc and FF:", DIRECT: "You chose the directly predicted PCE. A separate Gaussian Process predicts it, without Voc, Jsc and FF."}.get(key, f"One Gaussian Process predicts {out.symbol} directly from the 12 inputs.")
    formula = [how]
    if key == REBUILT:
        v, j, f = (float(Y[k].iloc[row]) for k in ("Voc_V", "Jsc_mAcm2", "FF_pct"))
        formula.append(Equation(rf"\text{{PCE}} = \frac{{V_{{oc}}\, J_{{sc}}\, FF}}{{100}} = \frac{{{v:.5f} \times {j:.4f} \times {f:.4f}}}{{100}} = {best:.4f}\,\%", f"PCE = Voc x Jsc x FF / 100 = {v:.5f} x {j:.4f} x {f:.4f} / 100 = {best:.4f}%"))
    change = changes(run, row)
    steps = [population(run),
        ("Criterion", [*formula, Equation(r"i^{*} = \arg\max_{i}\, y_{i}", f"Select the candidate with the largest {out.symbol}"), f"Only {out.symbol} counts. The other outputs have no influence."]),
        ("Ranking", [
            Table(["Rank", "Candidate", f"{out.symbol} ({out.unit})", "Below the highest", *(f"{x.symbol} ({x.unit})" for x in shown if x.key != key)],
                  [[str(n + 1), f"{r.rows[q] + 1:,}", _exact(value[q], out), _exact(best - value[q], out), *(output(Y[x.key].iloc[r.rows[q]], x) for x in shown if x.key != key)] for n, q in enumerate(order)], marked=(0,)),
            f"{near:,} other candidate{'s are' if near != 1 else ' is'} within one typical model error ({number(out.typical_error)} {out.error_unit}) of the highest value. The model cannot separate them with certainty." if near else f"No other candidate is within one typical model error ({number(out.typical_error)} {out.error_unit})."]),
        ("What it costs in the other outputs", [
            Table(["Output", "This candidate", "Highest value found", "Share of the highest (%)", "Change from the reference"],
                  [[x.symbol, output_with_unit(Y[x.key].iloc[row], x), output_with_unit(highest[x.key], x), f"{100 * Y[x.key].iloc[row] / highest[x.key]:.1f}" if highest[x.key] else "", "reference" if row == reference_row(run) else f"{c.signed} {c.unit}"] for x, c in zip(shown, change)])]),
        ("Final selection", [f"{_n(row).capitalize()} has the highest predicted {out.symbol}, {_value(best, out)}.", "**Ties:** the lowest candidate number is taken. " + ("No tie occurred." if ties == 1 else f"Here {ties} candidates are tied."), _others(run, row, f"Best {out.symbol}")])]
    why = {"Voc_V": "It shows how far recombination and band alignment limit the voltage inside your ranges.", "Jsc_mAcm2": "It shows how much light the cell can turn into current inside your ranges.",
           "FF_pct": "It shows how good the charge transport and the contacts can become inside your ranges."}.get(key, "Efficiency is the value that is usually compared between solar cells.")
    runner = f" The next-best candidate reaches {_value(value[order[1]], out)}." if len(order) > 1 else ""
    return Explanation(f"best:{key}", f"Best {out.symbol}", row, f"The candidate with the highest predicted {out.symbol}. Nothing else counts.", why + ("" if key in (REBUILT, DIRECT) else " The other outputs can be poor."),
        f"{_n(row).capitalize()} reaches {_value(best, out)}.{runner}", _considered(run, f"only {out.symbol}", f"the largest predicted {out.symbol}", "the other outputs, prediction uncertainty, tolerance to input deviations"), steps,
        [NOT_GLOBAL, "Choosing the highest of many predictions favours candidates whose prediction is a little too high. Look at the 90% interval before you rely on the value.", MODEL_ONLY],
        {"objective": key, "highest_value": best, "candidates_within_typical_error": near, "ranking": [{"candidate": int(r.rows[q]) + 1, "value": float(value[q])} for q in order]})


# --- most conservative -------------------------------------------------------------------------------------------------------------------------------

GROUPS = {"Benchmark": "Separate benchmark cells", "E": "Group E, three films", "D_lifetime": "Lifetime 50 to 200 ns", "D_thickness": "Thickness 3.3 to 4 µm", "D_doping": "Doping above 3 × 10¹⁶ cm⁻³"}


def _conservative(run, row):
    m, key = run.model, main_metric(run)
    out, (bounds, checked) = OUTPUT_BY_KEY[key], conservative(run)
    q, facts = factor(m, key), m.uncertainty
    first = bounds.iloc[0]
    y, s, low, high = first.Prediction, first.Deviation, first.Lower, first.Prediction + q * first.Deviation
    top = int(run.optimum.best.get(key, row))
    same = top == row
    t = bounds.assign(Upper=bounds.Prediction + q * bounds.Deviation)
    rows = [[str(n + 1), f"{int(b.Row) + 1:,}", _exact(b.Prediction, out), number(b.Deviation), _exact(b.Lower, out), _exact(b.Upper, out), "Selected" if n == 0 else f"Its lower bound is {first.Lower - b.Lower:.{out.decimals + 2}f} smaller"] for n, b in enumerate(t.itertuples())]
    plot = pd.DataFrame({"Name": [f"{int(x) + 1:,}" + (" (selected)" if x == row else "") for x in t.Row], "Value": t.Prediction, "Low": t.Lower, "High": t.Upper})
    if key == REBUILT:
        X, Y = run.inputs.iloc[[row]], run.outputs.iloc[[row]]
        S = m.deviations(X)
        a, R = contributions(S, Y)[0], np.array(facts["error_correlation"])
        names = [OUTPUT_BY_KEY[k] for k in ("Voc_V", "Jsc_mAcm2", "FF_pct")]
        sigma = ["Each Gaussian Process gives a standard deviation σ with its prediction. PCE is calculated from three predictions, so their deviations are propagated to first order, with the correlation R of the errors in the five-fold cross-validation.",
                 Equation(r"a = \frac{1}{100}\left(J F\,\sigma_V,\; V F\,\sigma_J,\; V J\,\sigma_F\right) \qquad \sigma_{PCE} = \sqrt{a\,R\,a^{T}}", "a = (J F s_V, V F s_J, V J s_F) / 100; s_PCE = sqrt(a R a^T)"),
                 Table(["Output", "Prediction", "σ", "Effect on PCE, a (points)"], [[x.symbol, _value(Y[x.key].iloc[0], x), f"{number(S[x.key].iloc[0])} {x.error_unit}", f"{p:.4f}"] for x, p in zip(names, a)]),
                 f"Correlations: Voc and Jsc {number(R[0, 1], 2)}, Voc and FF {number(R[0, 2], 2)}, Jsc and FF {number(R[1, 2], 2)}. Result: σ of PCE = **{s:.4f} points**."]
    else:
        sigma = [f"The Gaussian Process for {out.symbol} gives a standard deviation with its prediction: σ = **{number(s)} {out.error_unit}**."]
    measured = [[name, f"{facts['coverage'][g]['rows']:,}", f"{100 * coverage(m, g, key):.0f}%"] for g, name in GROUPS.items() if g in facts["coverage"]]
    steps = [population(run), ("Standard deviation of the prediction", sigma),
        ("Calibrated prediction interval", [
            Equation(r"L = \hat{y} - q\,\sigma \qquad U = \hat{y} + q\,\sigma", "L = y - q s; U = y + q s"),
            Equation(rf"L = {y:.4f} - {q:.4f} \times {s:.4f} = {low:.4f} \qquad U = {y:.4f} + {q:.4f} \times {s:.4f} = {high:.4f}", f"L = {y:.4f} - {q:.4f} x {s:.4f} = {low:.4f}; U = {y:.4f} + {q:.4f} x {s:.4f} = {high:.4f}"),
            f"q = {q:.4f} is the {DEFAULT_LEVEL:.0%} quantile of |error| / σ for {facts['calibration']['rows']} SCAPS simulations that were not used for training (Group {facts['calibration']['group']}, split conformal calibration).",
            Table(["Coverage measured on", "SCAPS simulations", f"Inside the {DEFAULT_LEVEL:.0%} interval"], measured, note=f"Nominal coverage: {DEFAULT_LEVEL:.0%}. Outside the trained doping range the intervals are far too narrow.")]),
        ("Selection criterion", [Equation(r"i^{*} = \arg\max_i \left(\hat{y}_i - q\,\sigma_i\right)", "Select the candidate with the largest y - q s"),
            f"Checked in the order of the prediction: after {checked:,} candidates, no remaining one could enter the list below, because a lower bound is never above its own prediction."]),
        ("Competing candidates", [Table(["Rank", "Candidate", f"{out.symbol} ({out.unit})", "σ", "Lower bound", "Upper bound", "Result"], rows, marked=(0,)),
            Chart("conservative_intervals", "Prediction and interval of the selected candidate and its competitors", "Dot: prediction. Bar: 90% interval. The candidate whose bar starts furthest to the right is selected. Overlapping bars mean that the model cannot separate the candidates with certainty.", plot, lambda: charts.interval_plot(plot, key))]),
        ("Final selection", [f"{_n(row).capitalize()} has the highest lower bound, {_value(low, out)}.",
            "It also has the highest prediction, so both criteria agree in this study." if same else f"The highest prediction belongs to {_n(top)}, {_value(run.outputs[key].iloc[top], out)}. Its interval starts lower, so its prediction is less certain.",
            "**Ties:** the higher prediction, then the lower candidate number.", _others(run, row, "Most conservative")])]
    return Explanation("conservative", "Most conservative", row,
        f"The safest high prediction. Every prediction has a {DEFAULT_LEVEL:.0%} interval. This strategy compares the lower ends of these intervals instead of the predictions.",
        "A high prediction in a region with few training simulations can be far off. The lower bound punishes uncertain predictions, so the selected candidate is high and well supported.",
        f"{_n(row).capitalize()} is predicted at {_value(y, out)}, and its interval starts at {_value(low, out)}, higher than for any other candidate.",
        _considered(run, f"{out.symbol} and its standard deviation", "the largest lower interval bound", "the other outputs, uncertainty of your inputs, errors of SCAPS itself"), steps,
        [f"The lower bound is not a guaranteed minimum. About {1 - DEFAULT_LEVEL:.0%} of SCAPS results lie outside the interval, and a real cell can be much worse.",
         "The coverage was measured for typical cells, not for a cell that was picked because its value is the highest. For such a cell the real coverage can be lower.", NOT_GLOBAL, MODEL_ONLY],
        {"metric": key, "level": DEFAULT_LEVEL, "factor_q": q, "prediction": float(y), "standard_deviation": float(s), "lower": float(low), "upper": float(high), "checked": checked, "ranking": [{"candidate": int(b.Row) + 1, "prediction": b.Prediction, "standard_deviation": b.Deviation, "lower": b.Lower} for b in bounds.itertuples()]})


# --- most tolerant -----------------------------------------------------------------------------------------------------------------------------------

def tolerance_table(run):
    """Statistics of every shortlisted candidate over its deviating scenarios, most tolerant first. Unrounded."""
    t = tolerant(run)
    v = t.values
    found = pd.DataFrame({"Candidate_number": t.rows + 1, "Nominal": run.outputs[t.key].to_numpy()[t.rows], "P10": t.low, "Mean": v.mean(1), "Median": np.median(v, 1), "P90": np.percentile(v, 90, 1),
                          "Standard_deviation": v.std(1, ddof=1), "Lowest": v.min(1), "Highest": v.max(1)})
    found = found.iloc[np.argsort(-t.low, kind="stable")].reset_index(drop=True)
    return found.assign(Rank=np.arange(1, len(found) + 1))[["Rank", *found.columns]]


def _deviation_ranges(run, t, row):
    """What each input may become: [(parameter, nominal, lowest, highest, cut at an edge)] in units of the model."""
    U, x, found = t.unit[np.flatnonzero(t.rows == row)[0]], run.inputs.iloc[row], []
    for j, k in enumerate(t.space.variable):
        ends = np.tile(U, (2, 1))
        ends[:, j] = np.clip([U[j] - t.step, U[j] + t.step], 0, 1)
        low, high = t.space.inputs(ends)[k]
        found.append((BY_KEY[k], x[k], low, high, U[j] < t.step or U[j] > 1 - t.step))
    return found


def _tolerant(run, row):
    t, key = tolerant(run), main_metric(run)
    out, units = OUTPUT_BY_KEY[key], {k: run.settings.unit(k) for k in BY_KEY}
    n, share, table = len(t.shift), TOLERANCE_PERCENTILE / 100, tolerance_table(run)
    i = int(np.flatnonzero(t.rows == row)[0])
    v, nominal = np.sort(t.values[i]), float(run.outputs[key].iloc[row])
    place = share * (n - 1)
    k = int(place)
    low = float(t.low[i])
    X, Y = t.of(row)
    unphysical = int((~np.logical_and.reduce(list(physical_checks(X, Y).values()))).sum())
    text = lambda p, x: with_unit(p.from_model(x, units[p.key]), units[p.key])
    ranges = _deviation_ranges(run, t, row)
    cut = [p.name.lower() for p, *_, edge in ranges if edge]
    fixed = [p.name.lower() for p in PARAMETERS if p.key not in t.space.variable]
    life = next(((p, lo, hi, x) for p, x, lo, hi, _ in ranges if p.log), None)
    first = table.iloc[0]
    sd = float(t.values[i].std(ddof=1))
    stats = [("Nominal prediction", nominal), ("Mean", v.mean()), ("Median", np.median(v)), ("Standard deviation", sd), ("Lowest scenario", v[0]), ("10th percentile", low), ("90th percentile", np.percentile(v, 90)), ("Highest scenario", v[-1])]
    top = int(run.optimum.best.get(key, row))
    shown = table.head(COMPETITORS)
    if top + 1 not in shown.Candidate_number.tolist():
        shown = pd.concat([shown, table[table.Candidate_number == top + 1]])
    from_front = len(run.optimum.pareto)
    hist = pd.DataFrame({"Scenario": np.arange(1, n + 1), key: t.values[i]})
    scores = pd.DataFrame({"Name": [f"{c:,}" for c in shown.Candidate_number], "Score": shown.P10, "Selected": shown.Candidate_number == row + 1})
    steps = [population(run),
        ("Shortlist", [f"Testing every candidate would need {n} extra predictions for each. Therefore only a shortlist of **{len(t.rows)}** candidates is tested: the {SHORTLIST} with the highest {out.symbol}" + (f" and {f'the {SHORTLIST // 2} Pareto-optimal ones with the highest {out.symbol}' if from_front > SHORTLIST // 2 else f'all {from_front} Pareto-optimal ones'}, without duplicates." if from_front else ".")]),
        ("Which inputs deviate, and how far", [
            Equation(rf"u' = \mathrm{{clip}}\left(u + \delta,\; 0,\; 1\right) \qquad \delta \in [-{t.step:.2f},\; +{t.step:.2f}]", f"u' = clip(u + d, 0, 1), d between -{t.step:.2f} and +{t.step:.2f}"),
            f"u is the position of an input inside its range: 0 is your minimum, 1 is your maximum. All {len(t.space.variable)} inputs with a range deviate **together**, by up to {t.step:.0%} of the range." + (f" Inputs on a logarithmic scale deviate by a factor: the {life[0].name.lower()} can become {text(life[0], life[1])} to {text(life[0], life[2])}." if life else ""),
            Table(["Input", "Nominal", "Lowest", "Highest", "Scale", "Edge of the range"], [[p.name, text(p, x), text(p, lo), text(p, hi), "logarithmic" if p.log else "linear", "cut off here" if edge else ""] for p, x, lo, hi, edge in ranges],
                  note=("Fixed inputs do not deviate: " + _list(fixed) + ". " if fixed else "") + ("The band gap keeps its position inside the limits that fit the selenium content, so it also moves with the selenium content." if GAP in t.space.variable and "Se_x" in t.space.variable else ""))]),
        ("Scenarios", [f"{n} scenarios from a scrambled Sobol sequence, evenly spread over the deviations, seed {t.seed} (seed of the study + 2). Every candidate gets the same relative deviations, so the comparison is fair.",
            f"A deviation beyond the range stops at its edge" + (f". This happens for: {_list(cut)}. These inputs can deviate fully to one side only." if cut else ", which does not happen for this candidate."),
            "All scenarios of this candidate pass the physical checks." if not unphysical else f"{unphysical} of {n} scenarios fail a physical check. The selection does not remove them."]),
        (f"Predicted {out.symbol} of the scenarios", [
            Chart("tolerance_histogram", f"Distribution of {out.symbol} over the deviating scenarios", f"Each bar counts scenarios of this one candidate. The distance between the nominal value and the 10th percentile is what deviations can cost.", hist, lambda: charts.histogram(t.values[i], key, [("Nominal", nominal), ("10th percentile", low)], title="Share of scenarios (%)", zero=False)),
            Table(["Statistic", f"{out.symbol} ({out.unit})"], [[a, _exact(b, out)] for a, b in stats], marked=(5,))]),
        ("10th percentile", [
            f"The {n} values are sorted, x₁ is the lowest. The 10th percentile lies at position 1 + {share:.2f} × ({n} − 1) = {1 + place:.1f}, between two values (linear interpolation).",
            Equation(rf"P_{{10}} = x_{{{k + 1}}} + {place - k:.1f}\,(x_{{{k + 2}}} - x_{{{k + 1}}}) = {v[k]:.4f} + {place - k:.1f} \times ({v[k + 1]:.4f} - {v[k]:.4f}) = {low:.4f}", f"P10 = x{k + 1} + {place - k:.1f} (x{k + 2} - x{k + 1}) = {v[k]:.4f} + {place - k:.1f} x ({v[k + 1]:.4f} - {v[k]:.4f}) = {low:.4f}"),
            "The 10th percentile is used instead of the lowest value, because the lowest of a few scenarios depends strongly on chance."]),
        ("Selection criterion and ranking", [Equation(r"i^{*} = \arg\max_{i \in \text{shortlist}} P_{10}(i)", "Select the shortlisted candidate with the largest P10"),
            Table(["Rank", "Candidate", "P10", "Nominal", "Mean", "SD", "Lowest", "Result"], [[f"{int(c.Rank)}", f"{int(c.Candidate_number):,}", *(_exact(x, out) for x in (c.P10, c.Nominal, c.Mean, c.Standard_deviation, c.Lowest)), "Selected" if c.Candidate_number == row + 1 else f"P10 is {first.P10 - c.P10:.{out.decimals + 2}f} lower" + (f", highest {out.symbol}" if c.Candidate_number == top + 1 else "")] for c in shown.itertuples()],
                  marked=tuple(q for q, c in enumerate(shown.Candidate_number) if c == row + 1)),
            Chart("tolerance_scores", "10th percentile of the selected candidate and its competitors", "Longer is better: even with deviations, 90% of the scenarios stay above this value.", scores, lambda: charts.scores(scores, f"10th percentile of {out.symbol} ({out.unit})"))]),
        ("Final selection", [f"{_n(row).capitalize()} keeps the highest 10th percentile of the shortlist, {_value(low, out)}. It loses {_exact(nominal - low, out)} {out.error_unit} against its nominal prediction.", "**Ties:** the lowest candidate number.", _others(run, row, "Most tolerant")])]
    return Explanation("tolerant", "Most tolerant", row,
        f"The candidate that stays good when fabrication is not exact. All inputs with a range deviate at the same time, in {n} different ways. The candidate with the best result in the worse cases wins.",
        f"No process hits every value exactly. A cell on a sharp peak of {out.symbol} is risky, and a cell on a broad plateau is safer.",
        f"In 90% of its {n} scenarios, {_n(row)} stays at or above {_value(low, out)}. Without deviations, {_value(nominal, out)} is predicted.",
        _considered(run, f"{out.symbol}", f"the largest 10th percentile over {n} scenarios", "the other outputs, prediction uncertainty of the model") + [f"**Inputs that deviate:** {_list([BY_KEY[q].name.lower() for q in t.space.variable])}"], steps,
        ["The deviations are an assumption: the same share of your range for every input. They are not measured manufacturing tolerances. With wider ranges, the deviations grow too.",
         "This is the spread between scenarios. It is not the uncertainty of the model, which the strategy Most conservative uses.",
         "Deviations stop at the edge of a range. Candidates near an edge therefore deviate less, which favours them slightly.", f"Only {len(t.rows)} candidates were tested, and {n} scenarios give a rough percentile.", NOT_GLOBAL, MODEL_ONLY],
        {"metric": key, "nominal": nominal, "p10": low, "mean": float(v.mean()), "median": float(np.median(v)), "standard_deviation": sd, "lowest": float(v[0]), "highest": float(v[-1]), "scenarios": n, "seed": t.seed, "step_of_range": t.step, "shortlist": len(t.rows),
         "deviations": {p.key: {"nominal": float(x), "lowest": float(lo), "highest": float(hi), "unit": p.unit, "cut_at_edge": bool(e)} for p, x, lo, hi, e in ranges}})


# --- Pareto set and alternatives ---------------------------------------------------------------------------------------------------------------------

def _dominated(run):
    """(the best-balanced candidate outside the Pareto set, a Pareto-optimal one that beats it) or None"""
    r, o = run.optimum.record, run.optimum
    outside = run.remember("balance ranking", lambda: balance_ranking(run)).query("not Pareto_optimal")
    if outside.empty:
        return None
    lost = int(outside.Candidate_number.iloc[0]) - 1
    v, F = r.values[np.flatnonzero(r.rows == lost)[0]], r.values[np.isin(r.rows, o.pareto)]
    return lost, int(r.rows[np.isin(r.rows, o.pareto)][((F >= v).all(1) & (F > v).any(1)).argmax()])


def _pareto(run, _):
    o, r = run.optimum, run.optimum.record
    outs, n, left = [OUTPUT_BY_KEY[k] for k in o.objectives], len(r.rows), len(o.pareto)
    symbols, example = _list([x.symbol for x in outs]), _dominated(run)
    steps = [population(run),
        ("Definition", [Equation(r"a \succ b \iff \forall k:\; y_k(a) \ge y_k(b) \;\;\text{and}\;\; \exists k:\; y_k(a) > y_k(b)", "a dominates b if a is at least as good in every objective and better in at least one"),
            "A candidate is Pareto-optimal if no other candidate dominates it. Candidates with exactly equal values do not dominate each other. The comparison uses unrounded predictions and no tolerance."]),
        ("Result", [Flow([("May be recommended", n, 0, ""), ("Pareto-optimal", left, n - left, "another candidate is at least as good in everything and better in one output")]),
            f"The set was calculated with **{symbols}**. The chart on the page shows only two of them at a time, so Pareto-optimal points need not lie on the edge of the cloud." if len(outs) > 2 else f"The set was calculated with **{symbols}**, the same two outputs as in the chart."])]
    if example:
        rows = [[f"Candidate {q + 1:,}", *(_exact(run.outputs[x.key].iloc[q], x) for x in outs), t] for q, t in zip(example, ("Dominated, not in the set", "At least as good in everything, better in one"))]
        steps.append(("Example of an excluded candidate", [Table(["", *(f"{x.symbol} ({x.unit})" for x in outs), "Result"], rows, note="The excluded candidate has the best balance score of all candidates outside the set.")]))
    steps.append(("From the set to recommendations", ["Being Pareto-optimal only means that nothing else is better in everything. A poor cell can belong to the set because it is the best in one output. Best balance is chosen from this set, and the alternative designs pass further filters."]))
    return Explanation("pareto", "Pareto-optimal candidates", None, "A candidate is Pareto-optimal if no other one is at least as good in every selected output and better in one. Improving it in one output always costs something in another.",
        "It removes every candidate that is worse without any advantage, and it needs no weights.", f"{left:,} of {n:,} candidates are Pareto-optimal in {symbols}.",
        _considered(run, symbols, "no other candidate dominates it", "how large a difference is, prediction uncertainty"), steps,
        ["Differences smaller than the model error also count, so a repeated study with other candidates gives a different set.", "The set describes the evaluated candidates, not the true Pareto front of the model.", MODEL_ONLY], {"objectives": o.objectives, "candidates": n, "pareto_optimal": [int(x) + 1 for x in o.pareto]})


def alternative_table(run):
    """Every Pareto-optimal candidate with the result of each filter for alternatives. Unrounded."""
    o, r = run.optimum, run.optimum.record
    at, picked = np.searchsorted(r.rows, o.pareto), {x[0]: (n + 1, x[1]) for n, x in enumerate(r.rounds)}
    t = pd.DataFrame({"Candidate_number": o.pareto + 1, **{k: r.values[at, j] for j, k in enumerate(o.objectives)}, "Largest_shortfall_pct": r.worst[at]})
    for name, stage in (("Within_shortfall_limit", "floor"), ("Not_already_a_best_design", "new"), ("Gain_above_model_error", "gain")):
        t[name] = np.isin(o.pareto, r.stages[stage])
    return t.assign(Chosen_in_round=[picked.get(x, (None, None))[0] for x in o.pareto], Distance_when_chosen=[picked.get(x, (None, None))[1] for x in o.pareto])


def _alternatives(run, _):
    o, r, ref = run.optimum, run.optimum.record, reference_row(run)
    outs, count, found = [OUTPUT_BY_KEY[k] for k in o.objectives], {k: len(x) for k, x in r.stages.items()}, trades(run)
    roles = {c.row: c.brief for c in designs(run)} | {c.row: c.brief for c in found}
    errors = ", ".join(f"{x.symbol} {number(x.typical_error)} {x.error_unit}" for x in outs)
    stages = [("May be recommended", len(r.rows), 0, ""), ("Pareto-optimal", count["pareto"], len(r.rows) - count["pareto"], "another candidate is at least as good in everything and better in one output"),
              (f"At most {ALTERNATIVE_FLOOR:.0f}% shortfall", count["floor"], count["pareto"] - count["floor"], "too far below one of the highest values"), ("Not shown yet", count["new"], count["floor"] - count["new"], "already the best balance or the highest in one output"),
              ("Clear gain", count["gain"], count["new"] - count["gain"], "no gain above the typical model error"), ("Most different", len(r.rounds), count["gain"] - len(r.rounds), "similar to a candidate that is already shown"),
              ("Alternatives", len(found), len(r.rounds) - len(found), "already listed as most conservative or most tolerant")]
    criteria = [["Pareto-optimal", "No other candidate dominates it", "No tolerance", "Removes candidates without any advantage"],
                ["Shortfall limit", "Largest shortfall at most the limit", f"{ALTERNATIVE_FLOOR:.0f}%", "An alternative must still be a usable cell. The limit is a convention"],
                ["Not shown yet", "Not the best balance and no highest value", "", "Avoids showing a cell twice"],
                ["Clear gain", "Gain over the reference above the model error in at least one objective", errors, "A smaller gain may be only a prediction error"],
                ["Most different", "Largest distance D to everything shown", f"At most {ALTERNATIVES}", "Avoids four nearly equal cells"]]
    steps = [population(run), ("Filters", [Flow(stages), Table(["Filter", "Rule", "Threshold", "Why"], criteria)])]
    if r.rounds:
        nearest = lambda q: roles.get(q) or f"candidate {q + 1:,}"
        steps.append(("Choosing the most different ones", [
            Equation(r"D_i = \min_{s\,\in\,\text{shown}} \sqrt{\sum_k \left(S_{i,k} - S_{s,k}\right)^2} \qquad i^{*} = \arg\max_i D_i", "D_i = smallest distance between the shortfalls of i and those of every candidate already shown; the largest D_i is chosen"),
            "S are the shortfalls in percent, as in Best balance. The list starts with the reference and the highest single values. After each round the chosen candidate joins it.",
            Table(["Round", "Chosen", "Distance D", "Nearest one already shown", "Runner-up (its D)"], [[str(n + 1), f"{a + 1:,}", f"{d:.2f}", nearest(b), f"{c + 1:,} ({e:.2f})" if c is not None else "none left"] for n, (a, d, b, c, e) in enumerate(r.rounds)])]))
    if found:
        steps.append(("Gains and sacrifices", [Equation(r"\Delta y = y_{\text{alternative}} - y_{\text{reference}}", "change = alternative - reference"),
            Table(["Alternative", "Candidate", *(x.symbol for x in shown_outputs(run)), "Largest gain in model errors"], [[c.brief, f"{c.row + 1:,}", *(f"{x.signed} {x.unit}" for x in changes(run, c.row)), f"{max(x.errors for x in changes(run, c.row) if x.kind == 'gain'):.1f}"] for c in found], note=f"Reference: {_n(ref)}. Sorted by {outs[-1].symbol}."),
            f"**Titles** name the largest gains in typical model errors, then the largest loss in percent of the reference. *Moderately higher*: a gain below {MODERATE:g} model errors. *Slightly reduced*: a loss below {SLIGHT:g}%. *Strongly reduced*: {STRONG:g}% or more. *Maintained*: equal at the precision of the result table."]))
    result = f"{len(found)} alternative{'s' if len(found) != 1 else ''} remain{'s' if len(found) == 1 else ''} from {count['pareto']:,} Pareto-optimal candidates." if found else "No candidate passes all filters in this study. The steps show where they drop out."
    return Explanation("alternatives", "Alternative designs", None, "Other good cells that gain something against the reference and give up something else. They are chosen to be clearly different from each other.",
        "The best balance is not right for every purpose. If you need more voltage or more current, an alternative shows what it costs.", result, _considered(run, _list([x.symbol for x in outs]), "Pareto-optimal, usable, clear gain, most different", "prediction uncertainty, tolerance to input deviations"), steps,
        [f"The limits of {ALTERNATIVE_FLOOR:.0f}% and one typical model error are conventions of SOLVANTA, set in src/optimisation.py and src/parameters.py.", "A gain above the typical model error is not statistically proven. Compare the 90% intervals.", NOT_GLOBAL, MODEL_ONLY],
        {"reference": ref + 1, "stages": {a: b for a, b, *_ in stages}, "rounds": [{"chosen": a + 1, "distance": d, "nearest_shown": b + 1, "runner_up": None if c is None else c + 1, "runner_up_distance": e} for a, d, b, c, e in r.rounds]})


def ranking(run, key):
    """(file name, unrounded table) with the complete ranking behind one strategy."""
    if key in ("balance", "pareto"):
        return "balance_ranking", balance_ranking(run)
    if key == "alternatives":
        return "alternative_filters", alternative_table(run)
    if key == "tolerant":
        return "tolerance_ranking", tolerance_table(run)
    if key == "conservative":
        q = factor(run.model, main_metric(run))
        t = conservative(run)[0]
        return "conservative_ranking", t.assign(Candidate_number=t.Row + 1, Upper=t.Prediction + q * t.Deviation, Rank=np.arange(1, len(t) + 1))[["Rank", "Candidate_number", "Prediction", "Deviation", "Lower", "Upper"]]
    r, k = run.optimum.record, key[5:]
    v = r.values[:, run.optimum.objectives.index(k)]
    order = np.argsort(-v, kind="stable")
    return f"ranking_{k}", pd.DataFrame({"Rank": np.arange(1, len(v) + 1), "Candidate_number": r.rows[order] + 1, k: v[order], "Domain": [DOMAIN[d] for d in run.domain[r.rows[order]]]})
