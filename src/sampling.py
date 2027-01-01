"""Scrambled Sobol sampling of the 12 inputs, in training units."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .parameters import BY_KEY, GAP, GAP_MARGIN, PARAMETERS, band_gap

METHOD = "Scrambled Sobol"
MIN_CANDIDATES, DEFAULT_CANDIDATES = 1_000, 10_000


@dataclass(frozen=True)
class Sample:
    table: pd.DataFrame         # one row per candidate, columns in the order of PARAMETERS
    requested: int
    duplicates_replaced: int


def sobol_candidates(ranges, count, seed):
    """ranges: {input: (min, max)} in training units. Returns exactly 'count' different candidates.

    A scrambled Sobol sequence can be stopped anywhere: the first N points are always the same for the same seed, and every power of two
    inside them is a complete balanced set. So the count is never rounded. Inputs that the model learned on a log10 scale are also
    sampled evenly on that scale, as in the training data. An input with minimum = maximum stays fixed.
    """
    if all(lo == hi for lo, hi in (ranges[p.key] for p in PARAMETERS)):
        raise ValueError("All 12 inputs are fixed, so there is only one combination. Give at least one input a range.")
    engine = qmc.Sobol(d=len(PARAMETERS), scramble=True, rng=np.random.default_rng(seed))
    table, drawn = None, 0
    for _ in range(8):                                          # more than one round only if rounding made two candidates equal
        need = count - (0 if table is None else len(table))
        new = scale(_next_points(engine, need), ranges)
        drawn += need
        table = (new if table is None else pd.concat([table, new], ignore_index=True)).drop_duplicates(ignore_index=True)
        if len(table) == count:
            return Sample(table, count, drawn - count)
    raise ValueError(f"The selected ranges are so narrow that only {len(table):,} different candidates exist. Widen a range or ask for fewer.")


def _next_points(engine, n):
    """The next n points of the sequence. SciPy only warns when n is not a power of two; see sobol_candidates."""
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The balance properties", category=UserWarning)
        return engine.random(n)


def gap_limits(se_x, low, high):
    """Band gaps to sample for each selenium content: the entered range, limited to GAP_MARGIN around the gap of the composition.

    The entered limit is kept where the researcher goes beyond the trained range on purpose, and where nothing would be left.
    Those candidates then count as outside the trained ranges."""
    p, middle = BY_KEY[GAP], band_gap(se_x)
    lo = np.maximum(low, middle - GAP_MARGIN) if low >= p.low else np.full_like(middle, low)
    hi = np.minimum(high, middle + GAP_MARGIN) if high <= p.high else np.full_like(middle, high)
    return np.where(lo <= hi, lo, low), np.where(lo <= hi, hi, high)


def scale(unit, ranges):
    """Points of the 12-dimensional unit cube as inputs. Column order as in PARAMETERS."""
    columns = {}
    for j, p in enumerate(PARAMETERS):
        lo, hi = ranges[p.key]
        if p.key == GAP:
            lo, hi = gap_limits(columns["Se_x"], lo, hi)
        v = 10 ** (np.log10(lo) + unit[:, j] * (np.log10(hi) - np.log10(lo))) if p.log else lo + unit[:, j] * (hi - lo)
        columns[p.key] = np.clip(v, lo, hi)
    return pd.DataFrame(columns)
