"""The recommended candidates of a study with the reason for each one: the best design for each role, and alternatives that trade one output for another.
Candidates with several roles are listed once with all their roles.

All of them are the best among the evaluated candidates, not proven optima of the model."""
from dataclasses import dataclass

import numpy as np

from .analysis import Unavailable
from .formatting import output_with_unit
from .optimisation import ALTERNATIVE_FLOOR
from .parameters import DIRECT, OUTPUT_BY_KEY, REBUILT, TARGETS
from .robust import TOLERANCE_STEP, deviating
from .uncertainty import DEFAULT_LEVEL, available, lower_bounds

SHORTLIST = 100             # candidates whose tolerance is calculated
COMPETITORS = 6             # best candidates that are kept for comparison

# Words in the titles of the alternatives
WORDS = {"Voc_V": "voltage", "Jsc_mAcm2": "current", "FF_pct": "fill factor", REBUILT: "efficiency", DIRECT: "efficiency"}
MODERATE = 2.0              # a gain below this many typical model errors is called "moderately higher"
SLIGHT, STRONG = 3.0, 15.0  # percent of the reference value: a smaller loss is "slightly", a larger one "strongly" reduced


@dataclass(frozen=True)
class Change:
    """Difference of one output from the reference, from unrounded predictions. Voltages are shown in mV."""
    out: object
    value: float
    percent: float          # of the reference value

    @property
    def kind(self):
        """'same' if the difference is zero at the precision of the result tables: below 0.5 mV, 0.005 mA/cm², 0.05 points FF or 0.005 points PCE."""
        return "same" if not float(f"{self.value:.{self.out.decimals}f}") else "gain" if self.value > 0 else "loss"

    @property
    def errors(self):
        """Size in typical model errors. Not a test of statistical significance."""
        return abs(self.value) / self.out.typical_error

    @property
    def amount(self):
        return f"{abs(self.value) * 1000:.0f}" if self.out.unit == "V" else f"{abs(self.value):.{self.out.decimals}f}"

    @property
    def signed(self):
        return {"gain": "+", "loss": "−", "same": "±"}[self.kind] + self.amount

    @property
    def unit(self):
        return f"{self.out.symbol} points" if self.out.unit == "%" else f"{'mV' if self.out.unit == 'V' else self.out.unit} {self.out.symbol}"


@dataclass(frozen=True)
class Choice:
    title: str              # all roles, joined, or "Alternative A: ..."
    row: int
    why: str
    pareto: bool            # member of the Pareto set of the selected objectives
    roles: tuple = ()       # ((role, its key number in words), ...); empty for an alternative

    @property
    def text(self):
        """Title of an alternative without its letter."""
        return self.title.split(": ", 1)[-1]

    @property
    def brief(self):
        """First role only, for axes and legends. No two candidates share a role, so it stays unique."""
        if not self.roles:
            return self.title.split(":")[0]
        first, *more = self.title.split(" + ")
        return first + (f" (+{len(more)} role{'s' if len(more) > 1 else ''})" if more else "")


def main_metric(run):
    """The efficiency if it is an objective, otherwise the first objective."""
    o = run.settings.objectives
    return run.settings.efficiency if run.settings.efficiency in o else o[0]


def shown_outputs(run):
    """Voc, Jsc, FF and the efficiency that is used for ranking."""
    return (*TARGETS[:3], OUTPUT_BY_KEY[run.settings.efficiency])


def changes(run, row):
    """Change of each output from the reference candidate."""
    a, b = run.outputs.iloc[row], run.outputs.iloc[reference_row(run)]
    return [Change(o, float(a[o.key] - b[o.key]), float((a[o.key] - b[o.key]) / b[o.key] * 100) if b[o.key] else 0.0) for o in shown_outputs(run)]


def choices(run):
    return run.remember("choices", lambda: _choices(run))


def designs(run):
    """The best design for each role."""
    return [c for c in choices(run) if c.roles]


def trades(run):
    """The alternatives that give up one output for another."""
    return [c for c in choices(run) if not c.roles]


def no_trades(run):
    """Why this study has no alternatives, in plain language."""
    o = run.optimum
    if o.balanced is None:
        return "Alternatives compare gains and sacrifices between objectives, and this study has only one objective. Select at least two to see them."
    if o.alternatives:
        return "The candidates that qualify as alternatives already appear in the table above, because they also have one of its roles."
    return (f"No other candidate of this study qualifies. An alternative must be Pareto-optimal, gain more than the typical model error in a selected output and stay within {ALTERNATIVE_FLOOR:.0f}% "
            "of every individual maximum. More candidates or wider ranges may give some.")


def _choices(run):
    o = run.optimum
    if o is None:
        return []
    found = []                                                                  # (role, row, reason, key number)
    if o.balanced is not None:
        worst = max(o.shortfall, key=o.shortfall.get)
        gap = f"{o.shortfall[worst]:.1f}% in {OUTPUT_BY_KEY[worst].symbol}"
        found.append(("Best balance", o.balanced, f"its largest shortfall from any individual maximum is the smallest: {gap}", f"largest shortfall {gap}"))
    for k, r in o.best.items():
        out = OUTPUT_BY_KEY[k]
        found.append((f"Best {out.symbol}", r, f"highest predicted {out.symbol} of all candidates considered, {output_with_unit(run.outputs[k].iloc[r], out)}", ""))
    out = OUTPUT_BY_KEY[main_metric(run)]
    if available(run.model):
        bounds = conservative(run)[0]
        r, bound = int(bounds.Row[0]), float(bounds.Lower[0])
        found.append(("Most conservative", r, f"highest lower bound of the {DEFAULT_LEVEL:.0%} interval against SCAPS, {out.symbol} at least {output_with_unit(bound, out)}",
                      f"{DEFAULT_LEVEL:.0%} interval of {out.symbol} starts at {output_with_unit(bound, out)}"))
    try:
        t = tolerant(run)
        r, low = int(t.rows[t.low.argmax()]), float(t.low.max())
        found.append(("Most tolerant", r, f"{out.symbol} stays at or above {output_with_unit(low, out)} in 90% of the cases when all its inputs deviate together by up to {TOLERANCE_STEP:.0%} of their range",
                      f"{out.symbol} stays at or above {output_with_unit(low, out)} in 90% of deviating cases"))
    except Unavailable:
        pass
    merged = {}
    for role, r, why, note in found:
        merged.setdefault(int(r), []).append((role, why, note))
    front = set(o.pareto.tolist()) or set(o.best.values())
    result = [Choice(" + ".join(q[0] for q in items), r, _sentence([q[1] for q in items]), r in front, tuple((q[0], q[2]) for q in items)) for r, items in merged.items()]
    others = [int(r) for r in o.alternatives if r not in merged]
    why = f"Pareto-optimal, gains more than the typical model error and gives up at most {ALTERNATIVE_FLOOR:.0f}% in any objective."
    return result + [Choice(f"Alternative {letter}: {text}", r, why, True) for letter, r, text in zip("ABCDEFGH", others, _titles([changes(run, r) for r in others]))]


def conservative(run):
    """Candidates with the highest lower bounds of the main metric, best first, and how many were checked."""
    return run.remember("conservative", lambda: lower_bounds(run.model, run.inputs, run.outputs, main_metric(run), np.flatnonzero(run.eligible), top=COMPETITORS))


def tolerant(run):
    """Deviating scenarios of a shortlist: the best candidates in the main metric and the best Pareto candidates."""
    def calculate():
        key, rows, front = main_metric(run), np.flatnonzero(run.eligible), run.optimum.pareto
        value = run.outputs[key].to_numpy()
        return deviating(run, np.unique(np.concatenate([rows[np.argsort(-value[rows], kind="stable")[:SHORTLIST]], front[np.argsort(-value[front], kind="stable")[:SHORTLIST // 2]]]).astype(int)), key)
    return run.remember("tolerant", calculate)


def _titles(every):
    """A title for each alternative. Those that would read the same get their own numbers."""
    plain = [describe(c) for c in every]
    return [describe(c, numbers=True) if plain.count(t) > 1 else t for c, t in zip(every, plain)]


def describe(change, numbers=False):
    """The main benefit and the main compromise in words, for example "Higher current with reduced voltage"."""
    word = lambda c: WORDS[c.out.key] + (f" (by {c.amount} {'points' if c.out.unit == '%' else c.unit.split()[0]})" if numbers else "")
    gains = sorted((c for c in change if c.kind == "gain" and c.errors > 1), key=lambda c: -c.errors)[:2]
    losses = sorted((c for c in change if c.kind == "loss"), key=lambda c: (WORDS[c.out.key] == "efficiency", c.percent))       # efficiency follows from the other three
    if not gains:
        return "Close to the reference"
    text = ("Moderately higher " if gains[0].errors < MODERATE else "Higher ") + " and ".join(map(word, gains))
    if not losses:
        return text + " without a visible loss"
    size = -losses[0].percent
    text += f" with {'slightly ' if size < SLIGHT else 'strongly ' if size >= STRONG else ''}reduced {word(losses[0])}"
    kept = [WORDS[c.out.key] for c in change if c.kind == "same"]
    return text + (f", {' and '.join(kept)} maintained" if kept else "")


def usefulness(run, row):
    """One or two sentences for the researcher, from the numbers of this study."""
    change = changes(run, row)
    gains, losses = [c for c in change if c.kind == "gain" and c.errors > 1], [c for c in change if c.kind == "loss"]
    top = max(gains or change, key=lambda c: c.errors)
    lost = min((c for c in losses if WORDS[c.out.key] != "efficiency"), key=lambda c: c.percent, default=None)
    text = f"Worth a closer look if {WORDS[top.out.key]} matters more to you than {WORDS[lost.out.key]}." if lost else f"Worth a closer look if {WORDS[top.out.key]} matters most to you."
    kept = 100 + change[3].percent
    return text + (" Its predicted efficiency is also higher." if change[3].kind == "gain" else " Its predicted efficiency is the same." if change[3].kind == "same" else f" It keeps {kept:.0f}% of the reference efficiency.")


def _sentence(parts):
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def reference_row(run):
    """The candidate all others are compared with: the best balance, or the best one for a single objective."""
    o = run.optimum
    return o.balanced if o.balanced is not None else o.best[o.objectives[0]]

