"""Pick configurations from evaluated candidates: individual maxima, the balanced candidate and Pareto alternatives.

No objective gets a weight. The balanced candidate is the one whose largest shortfall from an individual maximum is smallest, where the
shortfall is measured in percent of that maximum (a minimax rule). It always belongs to the Pareto set.
"""
from dataclasses import dataclass, field

import numpy as np

from .parameters import OUTPUT_BY_KEY

COMMON_WITHIN = 10.0        # percent: "common high-performing" means every selected output is within 10% of its own maximum
ALTERNATIVES = 4
ALTERNATIVE_FLOOR = 25.0    # percent: alternatives that give up more than this in any selected output are not listed


@dataclass
class Optimum:
    objectives: list
    best: dict                                  # {objective: row number of its maximum}
    balanced: int | None = None                 # row number; None when only one objective is selected
    shortfall: dict = field(default_factory=dict)       # of the balanced candidate, percent per objective
    common_exists: bool = False
    common_count: int = 0                       # how many candidates are within COMMON_WITHIN of every maximum
    pareto: np.ndarray = field(default_factory=lambda: np.empty(0, int))
    alternatives: list = field(default_factory=list)


def pareto_rows(V):
    """Row numbers of the non-dominated rows of V (every column is maximised). A row is dominated if another row is at least as good
    in every column and better in one."""
    order = np.argsort(-V.sum(1), kind="stable")        # strong rows first, so that most others drop out early
    alive, front = V[order], []
    while len(alive):
        top = alive[0]
        front.append(order[0])
        keep = (alive > top).any(1)                     # rows that beat 'top' somewhere survive
        twins = (alive == top).all(1)
        twins[0] = False
        keep |= twins                                   # an exact tie is not dominated
        alive, order = alive[keep], order[keep]
    return np.sort(np.array(front, int))


def shortfall_percent(V):
    top = V.max(0)
    return (top - V) / np.where(top > 0, top, 1) * 100


def optimise(Y, objectives, eligible):
    """Y: predictions of all candidates. eligible: rows that may be recommended."""
    if not objectives:
        raise ValueError("Select at least one objective.")
    rows = np.flatnonzero(eligible)
    if not len(rows):
        raise ValueError("No candidate can be recommended.")
    V = Y[list(objectives)].to_numpy()[rows]
    out = Optimum(list(objectives), {k: int(rows[V[:, j].argmax()]) for j, k in enumerate(objectives)})
    if len(objectives) == 1:
        return out

    gap = shortfall_percent(V)
    worst = gap.max(1)
    front = pareto_rows(V)
    pick = front[np.lexsort((gap[front].sum(1), worst[front]))[0]]
    out.balanced, out.pareto = int(rows[pick]), rows[front]
    out.shortfall = dict(zip(objectives, gap[pick].tolist()))
    out.common_count = int((worst <= COMMON_WITHIN).sum())
    out.common_exists = out.common_count > 0

    shown = [pick] + [int(V[:, j].argmax()) for j in range(len(objectives))]
    error = np.array([OUTPUT_BY_KEY[k].typical_error for k in objectives])      # a smaller gain than this is not a real trade-off
    pool = [i for i in front if worst[i] <= ALTERNATIVE_FLOOR and i not in shown and (V[i] - V[pick] > error).any()]
    while pool and len(out.alternatives) < ALTERNATIVES:        # each time the one that differs most from everything already shown
        distance = [np.linalg.norm(gap[shown] - gap[i], axis=1).min() for i in pool]
        chosen = pool.pop(int(np.argmax(distance)))
        shown.append(chosen)
        out.alternatives.append(int(rows[chosen]))
    out.alternatives.sort(key=lambda r: Y[list(objectives)[-1]].iloc[r], reverse=True)
    return out
