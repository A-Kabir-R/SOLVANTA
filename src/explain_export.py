"""The explanations of src/explain.py as files: one CSV for each ranking, one JSON and one PDF for all strategies of a study."""
import io
import json
import re
from dataclasses import asdict

from . import explain as ex
from .alternatives import tolerant
from .exporting import _csv, _pdf_tools, caveats, summary_rows


def ranking_csv(run, key):
    return _csv(run, ex.ranking(run, key)[1])


def tables(run):
    """{file name: unrounded table} for the study ZIP."""
    found = {}
    for key in ex.strategies(run):
        name, table = ex.ranking(run, key)
        found[f"selection/{name}.csv"] = table
    if "tolerant" in ex.strategies(run):
        t = tolerant(run)
        row = ex.strategies(run)["tolerant"][1]
        X, Y = t.of(row)
        found["selection/tolerance_scenarios.csv"] = X.join(Y).reset_index(drop=True).assign(Candidate_number=row + 1)
    return found


def _plain(part):
    """One part of a step as plain data. Charts give their numbers."""
    if isinstance(part, str):
        return part.replace("**", "").replace("*", "")
    if isinstance(part, ex.Equation):
        return {"equation": part.text, "latex": part.latex}
    if isinstance(part, ex.Flow):
        return {"stages": [{"stage": a, "candidates": b, "excluded": c, "reason": d} for a, b, c, d in part.stages]}
    if isinstance(part, ex.Chart):
        return {"chart": part.alt, "data": json.loads(part.table.to_json(orient="records"))}
    return asdict(part)


def selection_json(run):
    """Settings, method and every explanation. 'numbers' holds the unrounded values."""
    explained = [ex.explain(run, k) for k in ex.strategies(run)]
    return json.dumps({"study": run.id, "finished": run.finished, "model_md5": run.model_md5, "settings": dict(summary_rows(run)),
                       "ranges": {k: {"minimum": lo, "maximum": hi, "unit": unit} for k, (lo, hi, unit) in run.settings.entered.items()}, "notes": caveats(run), "not_available": ex.missing(run),
                       "strategies": [{"key": e.key, "name": e.name, "candidate": None if e.row is None else e.row + 1, "meaning": e.meaning, "useful": e.useful, "result": e.result, "considered": [_plain(c) for c in e.considered],
                                       "numbers": e.numbers, "steps": [{"step": n, "title": title, "content": [_plain(p) for p in parts]} for n, (title, parts) in enumerate(e.steps, 1)], "limits": e.limits} for e in explained]},
                      indent=1, ensure_ascii=False, default=lambda v: v.item()).encode("utf8")


def selection_pdf(run):
    """The justification of every recommendation, one chapter for each strategy."""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, Spacer

    from .charts import picture
    P, table, build, style = _pdf_tools(landscape(A4))
    head, body, width = style["head"], style["body"], 265 * mm
    rich = lambda text: Paragraph(re.sub(r"\*(.+?)\*", r"\1", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text.replace("&", "&amp;").replace("<", "&lt;"))), body)

    def grid(rows, **look):
        longest = [max(11, *(min(60, len(str(r[j])) + 2) for r in rows)) for j in range(len(rows[0]))]
        return table(rows, [width * min(1, sum(longest) / 135) * n / sum(longest) for n in longest], **look)

    def draw(part):
        if isinstance(part, ex.Equation):
            return [Spacer(1, 3), P(part.text, style["subtitle"]), Spacer(1, 3)]
        if isinstance(part, ex.Flow):
            return [grid([["Stage", "Candidates left", "Excluded", "Reason"]] + [[a, f"{b:,}", f"{c:,}" if c else "", d if c else ""] for a, b, c, d in part.stages])]
        if isinstance(part, ex.Table):
            return [grid([part.head] + part.rows, shaded=[i + 1 for i in part.marked])] + ([P(part.note, body)] if part.note else [])
        if isinstance(part, ex.Chart):
            image = Image(io.BytesIO(picture(part.draw(), width=620)))
            scale = min(150 * mm / image.imageWidth, 80 * mm / image.imageHeight)
            image.drawWidth, image.drawHeight, image.hAlign = image.imageWidth * scale, image.imageHeight * scale, "LEFT"
            return [Spacer(1, 4), image]
        return [rich(part), Spacer(1, 2)]

    found, facts = ex.strategies(run), summary_rows(run)
    half = (len(facts) + 1) // 2
    pairs = [[*facts[i], *(facts[i + half] if i + half < len(facts) else ("", ""))] for i in range(half)]
    story = [Paragraph("SOLVANTA", style["title"]), Spacer(1, 6), P("How every recommendation of this study was selected", style["subtitle"]), P("Settings", head), grid(pairs, header=False, bold=(0, 2)),
             P("Strategies", head), grid([["Strategy", "Candidate", "Definition"]] + [[name, "" if row is None else f"{row + 1:,}", text] for name, row, text in found.values()])]
    story += [P(f"Not available: {k}. {v}", body) for k, v in ex.missing(run).items()]
    title, parts = ex.population(run)                       # the same first step for every strategy, so it is printed once
    story.append(KeepTogether([P(title, head)] + [x for p in parts for x in draw(p)]))
    for key in found:
        e = ex.explain(run, key)
        story += [PageBreak(), P(e.name + (f": candidate {e.row + 1:,}" if e.row is not None else ""), style["title"]), Spacer(1, 6)]
        story += [rich(f"**{a}** {b}") for a, b in (("What it means.", e.meaning), ("Why it is useful.", e.useful), ("Why this result.", e.result))] + [rich("• " + c) for c in e.considered]
        for n, (title, parts) in enumerate(e.steps, 1):
            if n == 1:
                parts = [f"{int(run.eligible.sum()):,} of {len(run.inputs):,} candidates may be recommended, as shown in the first section."]
            first, *rest = [draw(p) for p in parts]
            story += [KeepTogether([P(f"Step {n}: {title}", head), *first])] + [x for p in rest for x in p]
        story += [KeepTogether([P("Limits", head)] + [rich("• " + x) for x in e.limits])]
    return build(story, f"SOLVANTA selection {run.id}")
