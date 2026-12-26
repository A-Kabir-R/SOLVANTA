"""One complete run: check the ranges, sample, predict, check the predictions, optimise. Independent of the user interface."""
import time
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from .optimisation import Optimum, optimise
from .parameters import BY_KEY, GAP, OUTPUT_BY_KEY, PARAMETERS
from .sampling import sobol_candidates
from .validation import beyond_training, check_range, gap_against_composition, inside_training, physically_plausible


class SettingsError(ValueError):
    """problems: {input or topic: message}"""

    def __init__(self, problems):
        super().__init__("; ".join(f"{k}: {v}" for k, v in problems.items()))
        self.problems = problems


@dataclass(frozen=True)
class Settings:
    entered: dict               # {input: (minimum, maximum, unit)} exactly as chosen by the researcher
    objectives: tuple
    count: int
    seed: int
    allow_extrapolation: bool = False

    def ranges(self):
        """The same ranges in training units."""
        return {k: (BY_KEY[k].to_model(lo, unit), BY_KEY[k].to_model(hi, unit)) for k, (lo, hi, unit) in self.entered.items()}

    def problems(self):
        found = {}
        for p in PARAMETERS:
            lo, hi, unit = self.entered[p.key]
            message = check_range(p.key, *(None if v is None else p.to_model(v, unit) for v in (lo, hi)))
            if message:
                found[p.name] = message
        if not found and all(lo == hi for lo, hi, _ in self.entered.values()):
            found["Ranges"] = "All 12 inputs are fixed, so there is only one combination. Give at least one input a range."
        if not self.objectives or any(k not in OUTPUT_BY_KEY for k in self.objectives):
            found["Objectives"] = "Select at least one objective."
        if not isinstance(self.count, int) or self.count < 1:
            found["Candidates"] = "Enter a whole number of candidates."
        return found

    def warnings(self):
        """{input: text} for ranges that leave the trained range."""
        ranges = self.ranges()
        found = {k: beyond_training(k, lo, hi) for k, (lo, hi) in ranges.items()}
        found[GAP] = found[GAP] or gap_against_composition(ranges["Se_x"], ranges[GAP])
        return {k: v for k, v in found.items() if v}


@dataclass
class Run:
    settings: Settings
    inputs: pd.DataFrame        # training units
    outputs: pd.DataFrame       # four predictions and the recalculated PCE
    inside: np.ndarray          # inside the trained ranges
    plausible: np.ndarray       # passes the physical checks
    optimum: Optimum | None     # None if no candidate may be recommended
    duplicates_replaced: int
    prediction_seconds: float
    total_seconds: float
    finished: str
    model_md5: str

    @property
    def eligible(self):
        return self.plausible & (self.inside | self.settings.allow_extrapolation)

    def recommended(self):
        """[(title, row number)] in display order. One row can carry several titles."""
        if self.optimum is None:
            return []
        o, short = self.optimum, {k: OUTPUT_BY_KEY[k].symbol for k in OUTPUT_BY_KEY}
        items = [(f"Best {short[k]}", r) for k, r in o.best.items()]
        if o.balanced is not None:
            items.insert(0, ("Best balance", o.balanced))
        items += [(f"Alternative {i}", r) for i, r in enumerate(o.alternatives, 1)]
        merged = {}
        for title, r in items:
            merged.setdefault(r, []).append(title)
        return [(" + ".join(t), r) for r, t in merged.items()]


def run_optimisation(settings, model, progress=None):
    problems = settings.problems()
    if problems:
        raise SettingsError(problems)
    start = time.perf_counter()
    sample = sobol_candidates(settings.ranges(), settings.count, settings.seed)
    X = sample.table
    before = time.perf_counter()
    Y = model.predict(X, progress)
    seconds = time.perf_counter() - before
    inside, plausible = inside_training(X), physically_plausible(X, Y)
    run = Run(settings, X, Y, inside, plausible, None, sample.duplicates_replaced, seconds, 0.0,
              datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %z"), model.source_md5)
    if run.eligible.any():
        run.optimum = optimise(Y, settings.objectives, run.eligible)
    run.total_seconds = time.perf_counter() - start
    return run
