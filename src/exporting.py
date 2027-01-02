"""CSV files, the PDF report and the study archive. Every number comes from the finished run, so downloads and screen agree."""
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from .alternatives import changes, choices, main_metric, reference_row
from .formatting import number, output, output_with_unit, with_unit
from .optimisation import COMMON_WITHIN
from .parameters import BY_KEY, DIRECT, FIXED_CONDITIONS, GAP_MARGIN, OUTPUT_BY_KEY, OUTPUTS, PARAMETERS, REBUILT, TARGETS
from .sampling import METHOD
from .uncertainty import DEFAULT_LEVEL, available, intervals
from .validation import DOMAIN

GAP_NOTE = f"Within the trained range, the band gap of each candidate is at most {GAP_MARGIN:g} eV from the value calculated from its selenium content, as in the training data."
PCE_NOTE = ("PCE is rebuilt from the predicted Voc × Jsc × FF (100 mW/cm²), so the four values always fit together. On 996 separate SCAPS cells its average error was 0.228 points, "
            "against 0.266 for the directly predicted PCE. The difference between the two is a consistency check, not an uncertainty.")
FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
NOTE = "Machine-learning predictions of simulated (SCAPS-1D) cells. Not measurements, not new SCAPS simulations, not fabricated cells."


def summary_rows(run):
    """The facts of a run as (label, text). Used on the screen, in the CSV header and in the PDF."""
    s, n = run.settings, len(run.inputs)
    rows = [
        ("Candidates requested", f"{s.count:,}"), ("Candidates generated", f"{n:,}"), ("Candidates evaluated", f"{len(run.outputs):,}"),
        ("Physically plausible", f"{int(run.plausible.sum()):,}"), ("Inside the trained ranges", f"{int(run.inside.sum()):,}"),
        ("Extrapolation, exploratory only", f"{int((run.domain == 1).sum()):,}"), ("Unsupported", f"{int((run.domain == 2).sum()):,}"),
        ("Considered for recommendation", f"{int(run.eligible.sum()):,}"), ("Study", run.id),
        ("Sampling method", METHOD), ("Random seed", str(s.seed)), ("Duplicates replaced", f"{run.duplicates_replaced:,}"),
        ("Objectives", ", ".join(f"maximise {OUTPUT_BY_KEY[k].symbol}" for k in s.objectives)),
        ("PCE used for ranking", "predicted directly" if s.efficiency == DIRECT else "rebuilt from Voc × Jsc × FF"),
        ("Prediction engine", "Gaussian Process, four estimators"), ("Prediction time", f"{run.prediction_seconds:.2f} s"),
        ("Total run time", f"{run.total_seconds:.2f} s"), ("Finished", run.finished)]
    return rows


def _table(run, rows=None):
    """Inputs with their original names in training units, the same values in other selected units, then the predictions."""
    pick = slice(None) if rows is None else rows
    X, Y = run.inputs.iloc[pick], run.outputs.iloc[pick]
    table = X.copy()
    for p in PARAMETERS:
        unit = run.settings.entered[p.key][2]
        if unit != p.unit:
            table[f"{p.name} [{unit}]"] = p.from_model(X[p.key].to_numpy(), unit)
    for o in OUTPUTS:
        table[f"Predicted_{o.key}"] = Y[o.key]
    table[f"Predicted_{REBUILT}"] = Y[REBUILT]
    table["PCE_difference_direct_rebuilt_points"] = (Y[DIRECT] - Y[REBUILT]).abs()
    table["Inside_trained_ranges"] = run.inside[pick]
    table["Prediction_domain"] = [DOMAIN[i] for i in run.domain[pick]]
    table["Physically_plausible"] = run.plausible[pick]
    return table


def _csv(run, table):
    head = ["SOLVANTA optimisation results", NOTE] + [f"{k}: {v}" for k, v in summary_rows(run)]
    head += [f"Range of {p.key}: {lo:.10g} to {hi:.10g} {unit}" for p in PARAMETERS for lo, hi, unit in [run.settings.entered[p.key]]]
    head += [GAP_NOTE,
             "Columns named like Thickness_um hold the model's own units. Columns with a unit in square brackets hold the unit selected in the application.",
             "Read this file in Python with pandas.read_csv(file, comment='#')"]
    text = "".join(f"# {line}\n" for line in head) + table.to_csv(index=False, float_format="%.8g", lineterminator="\n")
    return text.encode("utf-8-sig")         # the marker lets Excel show µ, Ω and · correctly


def best_csv(run):
    return _csv(run, _recommended_table(run))


def _recommended_table(run):
    items = choices(run)
    rows = [c.row for c in items]
    table = _table(run, rows)
    table.insert(0, "Candidate_number", [r + 1 for r in rows])
    table.insert(0, "Result", [c.title for c in items])
    table["Why_selected"], table["Pareto_optimal"] = [c.why for c in items], [c.pareto for c in items]
    if available(run.model):
        for k, (s, lo, hi) in intervals(run.model, run.inputs.iloc[rows], run.outputs.iloc[rows]).items():
            table[f"Standard_deviation_{k}"], table[f"Lower_{DEFAULT_LEVEL:.0%}_{k}"], table[f"Upper_{DEFAULT_LEVEL:.0%}_{k}"] = s, lo, hi
    return table


def all_csv(run):
    table = _table(run)
    table.insert(0, "Candidate_number", np.arange(1, len(table) + 1))
    return _csv(run, table)


def comparison(run):
    """Text table for the screen and the PDF: one row per input and output, one column per recommended configuration."""
    items = run.recommended()
    body = []
    for p in PARAMETERS:
        unit = run.settings.entered[p.key][2]
        body.append([p.name, "" if unit in ("ratio",) else unit] + [number(p.from_model(run.inputs[p.key].iloc[r], unit)) for _, r in items])
    for o in TARGETS:
        body.append([f"Predicted {o.symbol}", o.unit] + [output(run.outputs[o.key].iloc[r], o) for _, r in items])
    body.append(["Direct PCE, for comparison", "%"] + [output(run.outputs[DIRECT].iloc[r], OUTPUT_BY_KEY[DIRECT]) for _, r in items])
    body.append(["Difference direct and rebuilt", "points"] + [f"{abs(run.outputs[DIRECT].iloc[r] - run.outputs[REBUILT].iloc[r]):.2f}" for _, r in items])
    body.append(["Prediction domain", ""] + [DOMAIN[run.domain[r]].split(",")[0] for _, r in items])
    return pd.DataFrame(body, columns=["Quantity", "Unit"] + [t for t, _ in items])


def verdict(run):
    """Headline and explanation of the result, in plain language."""
    o = run.optimum
    if o is None:
        return ("No candidate can be recommended.",
                "Every candidate was outside the supported domain or failed a physical check. Move the ranges back inside the trained ranges.")
    names = [OUTPUT_BY_KEY[k].symbol for k in o.objectives]
    if o.balanced is None:
        out = OUTPUT_BY_KEY[o.objectives[0]]
        return (f"Highest predicted {out.symbol}: {output_with_unit(run.outputs[out.key].iloc[o.best[out.key]], out)}",
                f"One objective was selected, so this is the evaluated candidate with the largest predicted {out.symbol}.")
    if len(set(o.best.values())) == 1:
        return ("One configuration leads on every selected objective.",
                f"The same candidate has the highest predicted {_and(names)} of all candidates considered.")
    worst = max(o.shortfall, key=o.shortfall.get)
    gap = f"Its largest shortfall is {o.shortfall[worst]:.1f}% in {OUTPUT_BY_KEY[worst].symbol}. The individual maxima belong to different candidates, so no single one is best at everything."
    if o.common_exists:
        level = f"at least {100 - COMMON_WITHIN:.0f}% of the individual maximum in {_and(names)}"
        many = f"Only 1 candidate reaches {level}." if o.common_count == 1 else f"{o.common_count:,} candidates reach {level}. This is the most balanced of them."
        return ("One configuration performs well on every selected objective.", f"{many} {gap}")
    return ("No common high-performing configuration was found.",
            f"No candidate reaches {100 - COMMON_WITHIN:.0f}% of the individual maximum in {_and(names)} at the same time. The best compromise is shown instead. {gap}")


def trade_off(run, row):
    """How a candidate differs from the reference candidate in all four outputs, in words."""
    up, down = ([f"{c.amount} {c.unit}" for c in changes(run, row) if c.kind == kind] for kind in ("gain", "loss"))
    if not up and not down:
        return "This is the reference." if row == reference_row(run) else "Practically equal to the reference."
    return " ".join(f"{verb} {_and(words)}." for verb, words in (("Gains", up), ("Gives up", down)) if words)


def _and(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def caveats(run):
    """The scientific notes that belong to this run."""
    err = ", ".join(f"{o.symbol} ±{o.typical_error:g} {o.error_unit}" for o in TARGETS)
    notes = [NOTE,
             f"Average error against SCAPS inside the trained ranges: {err}. Smaller differences between configurations mean little.",
             PCE_NOTE if run.settings.efficiency == REBUILT else "You chose the directly predicted PCE for the ranking. The default is PCE rebuilt from Voc × Jsc × FF, which was closer to SCAPS in the benchmark.",
             "The recommended candidates are the best among the evaluated candidates, not proven optima.",
             GAP_NOTE,
             f"Kept constant in all training simulations: {', '.join(FIXED_CONDITIONS)}.",
             "Agreement with SCAPS is not experimental validation. Check promising configurations with a SCAPS simulation before fabrication."]
    warned = run.settings.warnings()
    if warned:
        notes.insert(1, "Extrapolation risk. " + " ".join(f"{BY_KEY[k].name}: {v}" for k, v in warned.items()))
    return notes


def _pdf_tools(page):
    """Fonts, styles, tables and the page footer. Returns everything the two PDF reports need."""
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Table

    if "STIX" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("STIX", FONTS / "STIXTwoText-Regular.ttf"))
        pdfmetrics.registerFont(TTFont("STIX-Bold", FONTS / "STIXTwoText-Bold.ttf"))
        pdfmetrics.registerFontFamily("STIX", normal="STIX", bold="STIX-Bold", italic="STIX", boldItalic="STIX-Bold")
    ink, teal, line, soft = (colors.HexColor(c) for c in ("#12233D", "#0B6E60", "#D9D3C5", "#F3F0E7"))
    style = lambda size, bold=False, **k: ParagraphStyle(f"s{size}{bold}{sorted(k.items())}", fontName="STIX-Bold" if bold else "STIX", fontSize=size, leading=size * 1.35, textColor=k.pop("color", ink), **k)
    title, head, body, cell, strong = style(22, True), style(13, True, spaceBefore=12, spaceAfter=5), style(9.5), style(8.2), style(8.2, True)
    P = lambda text, s=cell: Paragraph(escape(str(text)), s)

    def table(rows, widths, header=True, shaded=(), bold=(0,)):
        t = Table([[P(c, strong if (header and i == 0) or j in bold else cell) for j, c in enumerate(r)] for i, r in enumerate(rows)], colWidths=widths, repeatRows=int(header), hAlign="LEFT")
        look = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, line), ("TOPPADDING", (0, 0), (-1, -1), 2.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
        if header:
            look.append(("LINEBELOW", (0, 0), (-1, 0), 0.9, ink))
        look += [("BACKGROUND", (0, i), (-1, i), soft) for i in shaded]
        t.setStyle(look)
        return t

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("STIX", 7.5)
        canvas.setFillColor(ink)
        canvas.drawString(16 * mm, 9 * mm, "SOLVANTA. " + NOTE)
        canvas.drawRightString(page[0] - 16 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()

    def build(story, name):
        buffer = io.BytesIO()
        SimpleDocTemplate(buffer, pagesize=page, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=16 * mm, title=name, author="SOLVANTA").build(story, onFirstPage=footer, onLaterPages=footer)
        return buffer.getvalue()

    return P, table, build, {"title": title, "head": head, "body": body, "subtitle": style(10.5, color=teal)}


def pdf_report(run):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    from reportlab.platypus import KeepTogether, Paragraph, Spacer

    P, table, build, styles = _pdf_tools(landscape(A4))
    title, head, body = (styles[k] for k in ("title", "head", "body"))
    headline, explanation = verdict(run)
    story = [Paragraph("SOLVANTA", title), Spacer(1, 6), P("Optimisation report. CdSeₓTe₁₋ₓ thin-film solar cells.".replace("ₓ", "(x)").replace("₁₋(x)", "(1−x)"), styles["subtitle"]),
             P(headline, head), P(explanation, body)]
    facts = summary_rows(run)
    half = (len(facts) + 1) // 2
    pairs = [list(facts[i]) + (list(facts[i + half]) if i + half < len(facts) else ["", ""]) for i in range(half)]
    story.append(KeepTogether([P("Run summary", head), table(pairs, [52 * mm, 58 * mm, 45 * mm, 100 * mm], header=False, bold=(0, 2))]))
    story.append(KeepTogether([P("How to read these results", head)] + [Paragraph("• " + escape(n), body) for n in caveats(run)]))

    items = run.recommended()
    if items:
        per_page = 9                                        # configurations side by side; more would go into a second table
        full = comparison(run)
        for start in range(0, len(items), per_page):
            part = full.iloc[:, [0, 1, *range(2 + start, min(2 + start + per_page, full.shape[1]))]]
            rows = [list(part.columns)] + part.to_numpy().tolist()
            names = "Recommended configurations" + (" (continued)" if start else "")
            story.append(KeepTogether([P(names, head), table(rows, [50 * mm, 19 * mm] + [min(32 * mm, 196 * mm / (part.shape[1] - 2))] * (part.shape[1] - 2), shaded=range(13, 17))]))
        rows = [["Configuration", "Why it was selected", "Compared with the reference", "Pareto-optimal"]]
        rows += [[c.title, c.why, trade_off(run, c.row), "yes" if c.pareto else "no"] for c in choices(run)]
        many = (f"{len(run.optimum.pareto):,} candidates are Pareto-optimal: none of the others is at least as good in every selected objective and better in one. " if len(run.optimum.pareto) else "")
        story.append(KeepTogether([P("Why these configurations", head), P(many + f"The reference is candidate {reference_row(run) + 1:,}.", body), Spacer(1, 4), table(rows, [46 * mm, 105 * mm, 84 * mm, 24 * mm])]))
        if available(run.model):
            key = main_metric(run)
            shown = [OUTPUT_BY_KEY[key]] + [o for o in TARGETS if o.key != key]
            rows = [["Configuration"] + [f"{o.symbol} ({o.unit})" for o in shown]]
            bounds = intervals(run.model, run.inputs.iloc[[c.row for c in choices(run)]], run.outputs.iloc[[c.row for c in choices(run)]])
            for i, c in enumerate(choices(run)):
                rows.append([c.title] + [f"{output(run.outputs[o.key].iloc[c.row], o)} ({output(bounds[o.key][1][i], o)} to {output(bounds[o.key][2][i], o)})" for o in shown])
            story.append(KeepTogether([P(f"Prediction with its {DEFAULT_LEVEL:.0%} interval against SCAPS", head), table(rows, [72 * mm] + [46 * mm] * 4),
                                       P("The interval describes how far the trained model may be from a SCAPS simulation. It contains neither the uncertainty of the assumed inputs nor that of SCAPS or of a real cell.", body)]))

    warned = run.settings.warnings()
    rows = [["Input", "Selected minimum", "Selected maximum", "Trained range", "Column in the CSV files", "Status"]]
    for p in PARAMETERS:
        lo, hi, unit = run.settings.entered[p.key]
        rows.append([p.name, with_unit(lo, unit), with_unit(hi, unit), f"{number(p.from_model(p.low, unit))} to {with_unit(p.from_model(p.high, unit), unit)}",
                     p.key, "beyond the trained range" if p.key in warned else "fixed" if lo == hi else "inside"])
    story.append(KeepTogether([P("Selected ranges", head), table(rows, [55 * mm, 38 * mm, 38 * mm, 52 * mm, 42 * mm, 40 * mm])]))

    return build(story, "SOLVANTA optimisation report")


def single_pdf(result, units):
    """Two pages for one configuration. units: {input: unit to show}."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import KeepTogether, Paragraph, Spacer

    from .physics import DERIVED
    P, table, build, styles = _pdf_tools(A4)
    head, body, c = styles["head"], styles["body"], result.config
    story = [Paragraph("SOLVANTA", styles["title"]), Spacer(1, 6), P(f"Single prediction {c.id}: {c.name}", styles["subtitle"]), P(f"Origin: {c.origin}. Prediction domain: {result.domain_text}.", body)]
    story += [P("• " + r, body) for r in result.reasons]
    rows = [["Output", "Prediction", "Standard deviation", f"{DEFAULT_LEVEL:.0%} interval against SCAPS"]]
    for o in (*TARGETS, OUTPUT_BY_KEY[DIRECT]):
        s, lo, hi = result.interval(o.key)
        rows.append([o.name, output_with_unit(result.outputs[o.key], o)] + (["unavailable"] * 2 if s is None else [f"{number(s, 2)} {o.error_unit}", f"{output(lo, o)} to {output_with_unit(hi, o)}"]))
    story += [P("Predicted performance", head), table(rows, [62 * mm, 34 * mm, 38 * mm, 44 * mm]), P(f"Direct and rebuilt PCE differ by {result.consistency:.2f} points (a consistency check, not an uncertainty).", body)]
    rows = [["Input", "Value", "Trained range"]] + [[p.name, with_unit(p.from_model(c.inputs[p.key], units[p.key]), units[p.key]), f"{number(p.from_model(p.low, units[p.key]))} to {with_unit(p.from_model(p.high, units[p.key]), units[p.key])}"] for p in PARAMETERS]
    story.append(KeepTogether([P("Inputs", head), table(rows, [74 * mm, 46 * mm, 58 * mm])]))
    rows = [["Derived quantity", "Value", "Equation"]] + [[name, with_unit(float(result.derived[k]), unit or "ratio"), equation] for k, (name, unit, equation) in DERIVED.items()]
    story.append(KeepTogether([P("Derived with the equations of the SCAPS models", head), table(rows, [62 * mm, 36 * mm, 80 * mm])]))
    story.append(KeepTogether([P("Checks and limits", head)] + [P(f"• {'Passed' if ok else 'FAILED'}: {t}", body) for t, ok in result.checks] + [P("• " + PCE_NOTE, body), P("• " + NOTE, body)]))
    return build(story, f"SOLVANTA prediction {c.id}")


def methods(run):
    """How every analysis of this study was calculated, with its sizes. Plain data for the archive."""
    from . import analysis, influence, robust
    s = run.settings
    return {"study": run.id, "finished": run.finished, "model_md5": run.model_md5, "sampling": {"method": METHOD, "seed": s.seed, "requested": s.count, "generated": len(run.inputs)},
            "ranges": {k: {"minimum": lo, "maximum": hi, "unit": unit, "fixed": lo == hi, "scale": "logarithmic" if BY_KEY[k].log else "linear"} for k, (lo, hi, unit) in s.entered.items()},
            "objectives": list(s.objectives), "efficiency": s.efficiency, "exploratory_accepted": s.allow_extrapolation,
            "partial_dependence": {"reference_configurations": analysis.REFERENCES, "grid_points": analysis.CURVE_POINTS, "definition": "average of the predictions over the reference candidates, PCE rebuilt before averaging"},
            "two_input_maps": {"reference_configurations": analysis.MAP_REFERENCES, "grid": f"{analysis.MAP_POINTS} x {analysis.MAP_POINTS}"},
            "variance_shares": {"design_points": influence.BASE_POINTS, "estimators": "first order: Saltelli 2010; total: Jansen; pairs: Liu and Owen 2006", "seed": s.seed},
            "shap": {"explained": influence.EXPLAINED, "paths": influence.PATHS, "method": "permutation sampling with antithetic pairs, background: candidates of this study", "seed": s.seed},
            "robust_designs": {"designs": robust.DESIGNS, "scenarios": robust.SCENARIOS}, "notes": caveats(run)}


def study_tables(run):
    """{file name: table} of every analysis that applies to this study. Analyses without meaning are named in the second result."""
    from . import analysis, influence
    tables, skipped = {"candidates.csv": _table(run).assign(Candidate_number=np.arange(1, len(run.inputs) + 1))}, {}
    if run.optimum is not None:
        tables["recommended.csv"] = _recommended_table(run)
        if len(run.optimum.pareto):
            tables["pareto_set.csv"] = _table(run, run.optimum.pareto).assign(Candidate_number=run.optimum.pareto + 1)

    def add(name, calculate):
        try:
            tables[name] = calculate()
        except analysis.Unavailable as reason:
            skipped[name] = str(reason)
    add("statistics.csv", lambda: analysis.statistics(run).reset_index(names="Output"))
    for method in ("spearman", "pearson"):
        add(f"correlation_{method}.csv", lambda m=method: analysis.correlations(run, m)[0].reset_index(names="Quantity"))
    add("variance_shares.csv", lambda: pd.concat([influence.variance_table(influence.variance_shares(run), o.key).assign(Output=o.key) for o in TARGETS]))
    add("interaction_shares.csv", lambda: pd.concat([influence.pair_table(influence.interaction_shares(run), o.key).assign(Output=o.key) for o in TARGETS]))
    add("shap_values.csv", lambda: pd.concat([influence.explain(run).table(o.key).assign(Output=o.key) for o in TARGETS]))
    for k in run.settings.variable:
        add(f"curves/average_{k}.csv", lambda k=k: pd.concat([analysis.response(run, k).table(o.key).rename(columns={"x": k}).assign(Output=o.key) for o in TARGETS]))

        def single(k=k):
            r = analysis.response(run, k)
            return pd.DataFrame({"Configuration": np.repeat(np.arange(1, len(r.base) + 1), len(r.x)), k: np.tile(r.x, len(r.base)), **{o.key: r.Y[o.key].ravel() for o in TARGETS}})
        add(f"curves/individual_{k}.csv", single)
    for i, s in enumerate((v for v in run.cache.values() if isinstance(v, analysis.Surface)), 1):
        tables[f"maps/{i:02d}_{s.keys[0]}_{s.keys[1]}_{'average' if s.references > 1 else 'one_configuration'}.csv"] = s.table()
    if run.optimum is not None:
        from .explain_export import tables as selection
        tables.update(selection(run))
    return tables, skipped


def study_zip(run, figures=()):
    """The complete study. figures: [(file name, bytes)]. Maps are included if they were opened in the application."""
    import zipfile
    tables, skipped = study_tables(run)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, t in tables.items():
            z.writestr(f"tables/{name}", t.to_csv(index=False, float_format="%.8g", lineterminator="\n").encode("utf-8-sig"))
        for name, data in figures:
            z.writestr(f"figures/{name}", data)
        z.writestr("study.json", json.dumps({**methods(run), "not_available": skipped}, indent=1, ensure_ascii=False).encode("utf8"))
        z.writestr("report.pdf", pdf_report(run))
        if run.optimum is not None:
            from .explain_export import selection_json, selection_pdf
            z.writestr("selection.json", selection_json(run))
            z.writestr("selection.pdf", selection_pdf(run))
        z.writestr("README.txt", ("SOLVANTA study " + run.id + "\n\n" + "\n".join(f"- {n}" for n in caveats(run)) + "\n\nTables are in the units of the model (see study.json). Curves: average_* is the partial dependence, individual_* holds one curve for each "
                                  "reference configuration. Spreads between configurations are scenario variability, not prediction intervals.\n").encode("utf8"))
    return buffer.getvalue()
