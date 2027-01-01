"""One study: check the ranges, sample, predict, check the predictions, optimise. Independent of the user interface.

The finished Run is the single source for every later analysis: ranges, units, candidates, predictions, objectives, domain and model.
"""
import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from .optimisation import Optimum, optimise
from .parameters import BY_KEY, DIRECT, GAP, OUTPUT_BY_KEY, PARAMETERS, REBUILT
from .sampling import sobol_candidates
from .validation import EXPLORATORY, IN_DOMAIN, beyond_training, check_range, classify, gap_against_composition, physically_plausible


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
    allow_extrapolation: bool = False       # the researcher accepted exploratory candidates; unsupported ones are never recommended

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
            found["Ranges"] = "All 12 inputs are fixed, so there is only one combination. Use Single Prediction for it, or give at least one input a range."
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

    @property
    def variable(self):
        """Inputs with a range, in display order."""
        return [p.key for p in PARAMETERS if self.entered[p.key][0] != self.entered[p.key][1]]

    def unit(self, key):
        return self.entered[key][2]

    @property
    def efficiency(self):
        """The efficiency that is optimised: rebuilt PCE unless the researcher chose the direct prediction."""
        return DIRECT if DIRECT in self.objectives else REBUILT


@dataclass
class Run:
    settings: Settings
    inputs: pd.DataFrame        # training units
    outputs: pd.DataFrame       # four predictions and the rebuilt PCE
    domain: np.ndarray          # IN_DOMAIN, EXPLORATORY or UNSUPPORTED
    plausible: np.ndarray       # passes the physical checks
    optimum: Optimum | None     # None if no candidate may be recommended
    duplicates_replaced: int
    prediction_seconds: float
    total_seconds: float
    finished: str
    model: object = field(repr=False)
    cache: dict = field(default_factory=dict, repr=False)       # results of analyses. A new study is a new Run with an empty cache

    @property
    def inside(self):
        return self.domain == IN_DOMAIN

    @property
    def eligible(self):
        """Rows that may be recommended and that the analyses may use."""
        return self.plausible & (self.domain <= self.highest_domain)

    @property
    def highest_domain(self):
        return EXPLORATORY if self.settings.allow_extrapolation else IN_DOMAIN

    @property
    def model_md5(self):
        return self.model.source_md5

    @property
    def id(self):
        """Short name of the study, the same for the same settings and model."""
        s = self.settings
        text = repr((sorted((k, tuple(map(repr, v))) for k, v in s.ranges().items()), s.objectives, s.count, s.seed, s.allow_extrapolation, self.model_md5))
        return hashlib.sha256(text.encode()).hexdigest()[:8]

    def remember(self, key, calculate):
        """Result of an analysis, calculated once per study."""
        if key not in self.cache:
            self.cache[key] = calculate()
        return self.cache[key]

    def recommended(self):
        """[(title, row number)] in display order. One row can carry several titles. The reasons are in src/alternatives.py."""
        from .alternatives import choices
        return [(c.title, c.row) for c in choices(self)]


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
    run = Run(settings, X, Y, classify(X), physically_plausible(X, Y), None, sample.duplicates_replaced, seconds, 0.0,
              datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %z"), model)
    if run.eligible.any():
        run.optimum = optimise(Y, settings.objectives, run.eligible)
    run.total_seconds = time.perf_counter() - start
    return run
