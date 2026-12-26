"""CSV files and the PDF report. Every number comes from the finished run, so downloads and screen agree."""
import io
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from .formatting import number, output, output_with_unit, with_unit
from .optimisation import COMMON_WITHIN
from .parameters import BY_KEY, FIXED_CONDITIONS, GAP_MARGIN, OUTPUT_BY_KEY, OUTPUTS, PARAMETERS, REBUILT
from .sampling import METHOD

GAP_NOTE = f"Within the trained range, the band gap of each candidate is at most {GAP_MARGIN:g} eV from the value calculated from its selenium content, as in the training data."
FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
NOTE = "Machine-learning predictions of simulated (SCAPS-1D) cells. Not measurements, not new SCAPS simulations, not fabricated cells."


def summary_rows(run):
    """The facts of a run as (label, text). Used on the screen, in the CSV header and in the PDF."""
    s, n = run.settings, len(run.inputs)
    rows = [
        ("Candidates requested", f"{s.count:,}"), ("Candidates generated", f"{n:,}"), ("Candidates evaluated", f"{len(run.outputs):,}"),
        ("Physically plausible", f"{int(run.plausible.sum()):,}"), ("Inside the trained ranges", f"{int(run.inside.sum()):,}"),
        ("Considered for recommendation", f"{int(run.eligible.sum()):,}"),
        ("Sampling method", METHOD), ("Random seed", str(s.seed)), ("Duplicates replaced", f"{run.duplicates_replaced:,}"),
        ("Objectives", ", ".join(f"maximise {OUTPUT_BY_KEY[k].symbol}" for k in s.objectives)),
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
    table["Inside_trained_ranges"] = run.inside[pick]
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
    items = run.recommended()
    table = _table(run, [r for _, r in items])
    table.insert(0, "Candidate_number", [r + 1 for _, r in items])
    table.insert(0, "Result", [t for t, _ in items])
    return _csv(run, table)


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
    for o in OUTPUTS:
        body.append([f"Predicted {o.symbol}", o.unit] + [output(run.outputs[o.key].iloc[r], o) for _, r in items])
    body.append(["PCE from Voc × Jsc × FF", "%"] + [output(run.outputs[REBUILT].iloc[r], OUTPUT_BY_KEY["PCE_pct"]) for _, r in items])
    return pd.DataFrame(body, columns=["Quantity", "Unit"] + [t for t, _ in items])


def verdict(run):
    """Headline and explanation of the result, in plain language."""
    o = run.optimum
    if o is None:
        return ("No candidate can be recommended.",
                "Every candidate was outside the trained ranges or failed a physical check. Move the ranges back inside the trained ranges, "
                "or allow recommendations outside them.")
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
    """How an alternative differs from the balanced candidate, in words."""
    o, up, down = run.optimum, [], []
    for k in o.objectives:
        out = OUTPUT_BY_KEY[k]
        change = run.outputs[k].iloc[row] - run.outputs[k].iloc[o.balanced]
        text = f"{abs(change):.{out.decimals}f} {out.unit if out.unit != '%' else 'points'} {out.symbol}"
        if float(f"{abs(change):.{out.decimals}f}"):
            (up if change > 0 else down).append(text)
    if up and down:
        return f"Gains {_and(up)}. Gives up {_and(down)}."
    return "Practically equal to the best balance." if not up and not down else (f"Gains {_and(up)}." if up else f"Gives up {_and(down)}.")


def _and(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def caveats(run):
    """The scientific notes that belong to this run."""
    err = ", ".join(f"{o.symbol} ±{o.typical_error:g} {o.error_unit}" for o in OUTPUTS)
    notes = [NOTE,
             f"Average error against SCAPS inside the trained ranges: {err}. Smaller differences between configurations mean little.",
             "PCE is predicted directly. PCE from Voc × Jsc × FF is shown beside it as a check and never replaces it.",
             GAP_NOTE,
             f"Kept constant in all training simulations: {', '.join(FIXED_CONDITIONS)}.",
             "Agreement with SCAPS is not experimental validation. Check promising configurations with a SCAPS simulation before fabrication."]
    warned = run.settings.warnings()
    if warned:
        notes.insert(1, "Extrapolation risk. " + " ".join(f"{BY_KEY[k].name}: {v}" for k, v in warned.items()))
    return notes


def pdf_report(run):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table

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
        canvas.drawRightString(landscape(A4)[0] - 16 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()

    headline, explanation = verdict(run)
    story = [Paragraph("SOLVANTA", title), Spacer(1, 6), P("Optimisation report. CdSeₓTe₁₋ₓ thin-film solar cells.".replace("ₓ", "(x)").replace("₁₋(x)", "(1−x)"), style(10.5, color=teal)),
             P(headline, head), P(explanation, body)]

    items = run.recommended()
    if items:
        per_page = 9                                        # configurations side by side; more would go into a second table
        full = comparison(run)
        for start in range(0, len(items), per_page):
            part = full.iloc[:, [0, 1, *range(2 + start, min(2 + start + per_page, full.shape[1]))]]
            rows = [list(part.columns)] + part.to_numpy().tolist()
            names = "Recommended configurations" + (" (continued)" if start else "")
            story.append(KeepTogether([P(names, head), table(rows, [50 * mm, 19 * mm] + [min(32 * mm, 196 * mm / (part.shape[1] - 2))] * (part.shape[1] - 2), shaded=range(13, 18))]))
        if run.optimum.balanced is not None and run.optimum.alternatives:
            rows = [["Configuration", "Compared with the best balance"]] + [[f"Alternative {i}", trade_off(run, r)] for i, r in enumerate(run.optimum.alternatives, 1)]
            story.append(KeepTogether([P("Pareto-optimal alternatives", head),
                                       P(f"{len(run.optimum.pareto):,} candidates are Pareto-optimal: none of the others is at least as good in every selected objective and better in one. "
                                         "These differ most from each other.", body), Spacer(1, 4), table(rows, [40 * mm, 190 * mm])]))

    facts = summary_rows(run)
    half = (len(facts) + 1) // 2
    pairs = [list(facts[i]) + (list(facts[i + half]) if i + half < len(facts) else ["", ""]) for i in range(half)]
    story.append(KeepTogether([P("Run summary", head), table(pairs, [52 * mm, 58 * mm, 45 * mm, 100 * mm], header=False, bold=(0, 2))]))
    warned = run.settings.warnings()
    rows = [["Input", "Selected minimum", "Selected maximum", "Trained range", "Column in the CSV files", "Status"]]
    for p in PARAMETERS:
        lo, hi, unit = run.settings.entered[p.key]
        rows.append([p.name, with_unit(lo, unit), with_unit(hi, unit), f"{number(p.from_model(p.low, unit))} to {with_unit(p.from_model(p.high, unit), unit)}",
                     p.key, "beyond the trained range" if p.key in warned else "fixed" if lo == hi else "inside"])
    story.append(KeepTogether([P("Selected ranges", head), table(rows, [55 * mm, 38 * mm, 38 * mm, 52 * mm, 42 * mm, 40 * mm])]))
    story.append(KeepTogether([P("How to read these results", head)] + [Paragraph("• " + escape(n), body) for n in caveats(run)]))

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=landscape(A4), leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=16 * mm,
                      title="SOLVANTA optimisation report", author="SOLVANTA").build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
