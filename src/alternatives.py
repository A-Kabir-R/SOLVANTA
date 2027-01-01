"""The recommended candidates of a study with the reason for each one. Candidates with several roles are listed once with all their roles.

All of them are the best among the evaluated candidates, not proven optima of the model."""
from dataclasses import dataclass

import numpy as np

from .analysis import Unavailable
from .formatting import output_with_unit
from .optimisation import ALTERNATIVE_FLOOR
from .parameters import OUTPUT_BY_KEY
from .robust import TOLERANCE_STEP, tolerance
from .uncertainty import DEFAULT_LEVEL, available, highest_lower_bound

SHORTLIST = 100             # candidates whose tolerance is calculated


@dataclass(frozen=True)
class Choice:
    title: str              # all roles, joined
    row: int
    why: str
    pareto: bool            # member of the Pareto set of the selected objectives

    @property
    def brief(self):
        """First role only, for axes and legends. No two candidates share a role, so it stays unique."""
        first, *more = self.title.split(" + ")
        return first + (f" (+{len(more)} role{'s' if len(more) > 1 else ''})" if more else "")


def main_metric(run):
    """The efficiency if it is an objective, otherwise the first objective."""
    o = run.settings.objectives
    return run.settings.efficiency if run.settings.efficiency in o else o[0]


def choices(run):
    return run.remember("choices", lambda: _choices(run))


def _choices(run):
    o = run.optimum
    if o is None:
        return []
    found = []                                                                  # (role, row, reason)
    if o.balanced is not None:
        worst = max(o.shortfall, key=o.shortfall.get)
        found.append(("Best balance", o.balanced, f"its largest shortfall from any individual maximum is the smallest: {o.shortfall[worst]:.1f}% in {OUTPUT_BY_KEY[worst].symbol}"))
    for k, r in o.best.items():
        out = OUTPUT_BY_KEY[k]
        found.append((f"Best {out.symbol}", r, f"highest predicted {out.symbol} of all candidates considered, {output_with_unit(run.outputs[k].iloc[r], out)}"))
    key, rows = main_metric(run), np.flatnonzero(run.eligible)
    out = OUTPUT_BY_KEY[key]
    if available(run.model):
        r, bound, _ = highest_lower_bound(run.model, run.inputs, run.outputs, key, rows)
        found.append(("Most conservative", r, f"highest lower bound of the {DEFAULT_LEVEL:.0%} interval against SCAPS, {out.symbol} at least {output_with_unit(bound, out)}"))
    try:
        r, low = _most_tolerant(run, key, rows)
        found.append(("Most tolerant", r, f"{out.symbol} stays at or above {output_with_unit(low, out)} in 90% of the cases when all its inputs deviate together by up to {TOLERANCE_STEP:.0%} of their range"))
    except Unavailable:
        pass
    taken = {r for _, r, _ in found}
    for r in o.alternatives:
        if r not in taken:
            found.append((_trade_name(run, r), r, f"Pareto-optimal, gains more than the typical model error and gives up at most {ALTERNATIVE_FLOOR:.0f}% in any objective"))
    merged = {}
    for role, r, why in found:
        merged.setdefault(int(r), []).append((role, why))
    front, titles, result = set(o.pareto.tolist()) or set(o.best.values()), {}, []
    for r, items in merged.items():
        title = " + ".join(role for role, _ in items)
        titles[title] = n = titles.get(title, 0) + 1                            # two trade-offs can gain the same outputs
        result.append(Choice(title if n == 1 else f"{title} ({n})", r, _sentence([why for _, why in items]), r in front))
    return result


def _most_tolerant(run, key, rows):
    """Checked for a shortlist: the best candidates in the main metric and the best Pareto candidates."""
    value = run.outputs[key].to_numpy()
    front = run.optimum.pareto
    pick = np.unique(np.concatenate([rows[np.argsort(-value[rows], kind="stable")[:SHORTLIST]], front[np.argsort(-value[front], kind="stable")[:SHORTLIST // 2]]]).astype(int))
    low = tolerance(run, pick, key)
    i = int(low.argmax())
    return int(pick[i]), float(low[i])


def _trade_name(run, r):
    """Names the outputs in which this candidate clearly gains on the balanced one."""
    gains = [OUTPUT_BY_KEY[k].symbol for k in run.optimum.objectives
             if run.outputs[k].iloc[r] - run.outputs[k].iloc[run.optimum.balanced] > OUTPUT_BY_KEY[k].typical_error]
    return "Trade-off for " + " and ".join(gains)


def _sentence(parts):
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def reference_row(run):
    """The candidate all others are compared with: the best balance, or the best one for a single objective."""
    o = run.optimum
    return o.balanced if o.balanced is not None else o.best[o.objectives[0]]

