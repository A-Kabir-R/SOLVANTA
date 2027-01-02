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
class Record:
    """What optimise() calculated on the way. The explanations read these values, so they cannot differ from the selection.
    Candidates are given by their row number in the full table; the arrays have one row for each entry of 'rows'."""
    rows: np.ndarray                            # candidates that may be recommended
    values: np.ndarray                          # their predictions, one column per objective
    top: np.ndarray                             # highest value of each objective
    gap: np.ndarray                             # shortfall from that value in percent
    worst: np.ndarray                           # largest shortfall of each candidate: the balance score
    total: np.ndarray                           # sum of its shortfalls: decides ties
    stages: dict = field(default_factory=dict)  # {filter for alternatives: rows left after it}
    rounds: list = field(default_factory=list)  # [(chosen row, distance, nearest row already shown, runner-up row or None, its distance)]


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
    record: Record | None = field(default=None, repr=False)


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
    gap = shortfall_percent(V)
    worst, total = gap.max(1), gap.sum(1)
    out.record = record = Record(rows, V, V.max(0), gap, worst, total)
    if len(objectives) == 1:
        return out

    front = pareto_rows(V)
    pick = front[np.lexsort((total[front], worst[front]))[0]]
    out.balanced, out.pareto = int(rows[pick]), rows[front]
    out.shortfall = dict(zip(objectives, gap[pick].tolist()))
    out.common_count = int((worst <= COMMON_WITHIN).sum())
    out.common_exists = out.common_count > 0

    shown = [pick] + [int(V[:, j].argmax()) for j in range(len(objectives))]
    error = np.array([OUTPUT_BY_KEY[k].typical_error for k in objectives])      # a smaller gain than this is not a real trade-off
    within = [i for i in front if worst[i] <= ALTERNATIVE_FLOOR]
    other = [i for i in within if i not in shown]
    pool = [i for i in other if (V[i] - V[pick] > error).any()]
    record.stages = {"pareto": rows[front], "floor": rows[within], "new": rows[other], "gain": rows[pool]}
    while pool and len(out.alternatives) < ALTERNATIVES:        # each time the one that differs most from everything already shown
        apart = [np.linalg.norm(gap[shown] - gap[i], axis=1) for i in pool]
        distance = [d.min() for d in apart]
        best, *more = np.argsort(-np.array(distance), kind="stable")
        record.rounds.append((int(rows[pool[best]]), float(distance[best]), int(rows[shown[int(apart[best].argmin())]]), *((int(rows[pool[more[0]]]), float(distance[more[0]])) if more else (None, None))))
        chosen = pool.pop(int(best))
        shown.append(chosen)
        out.alternatives.append(int(rows[chosen]))
    out.alternatives.sort(key=lambda r: Y[list(objectives)[-1]].iloc[r], reverse=True)
    return out
