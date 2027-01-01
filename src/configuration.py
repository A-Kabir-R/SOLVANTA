"""One fully specified solar cell, wherever it comes from, and everything the model can say about it.

Every view hands over the same kind of object, so the inspector, the collection and the SCAPS export work the same way for all of them. An average over many
cells (a point of a partial dependence curve, a histogram bar, a correlation) is not a configuration and is never turned into one."""
import hashlib
import json
from dataclasses import dataclass, field, replace

import pandas as pd

from .parameters import BY_KEY, DIRECT, GAP, PARAMETERS, REBUILT, band_gap
from .physics import derive
from .uncertainty import DEFAULT_LEVEL, available, intervals
from .validation import DOMAIN, IN_DOMAIN, MAX_PCE_GAP, Support, check_range, classify, domain_reasons, physically_plausible

GAP_FOR_ABSORPTION = (1.15, 2.0)        # eV; the CdTe absorption table can be shifted to these gaps


@dataclass(frozen=True)
class Configuration:
    inputs: dict = field(hash=False)        # the 12 inputs in training units, full precision
    name: str = "Configuration"
    origin: str = "entered by hand"         # which view or study it comes from
    study: str = ""
    candidate: int | None = None            # number of the candidate in the study, counted from 1
    evaluated_again: bool = False           # a point between evaluated points that was predicted on its own

    def __post_init__(self):
        object.__setattr__(self, "inputs", {p.key: float(self.inputs[p.key]) for p in PARAMETERS})

    @property
    def id(self):
        """The same inputs always give the same identifier, whatever the name."""
        return hashlib.sha256(",".join(float(self.inputs[p.key]).hex() for p in PARAMETERS).encode()).hexdigest()[:10]

    @property
    def file_name(self):
        return f"SOLVANTA_{self.id}"

    def table(self):
        return pd.DataFrame([self.inputs])

    def renamed(self, name):
        return replace(self, name=name.strip() or self.name)


@dataclass
class Result:
    config: Configuration
    outputs: dict                   # four predictions and the rebuilt PCE
    bounds: dict | None             # {output: (standard deviation, lower, upper)}; None if the uncertainty is unavailable
    domain: int
    reasons: list                   # why it is not in the domain
    checks: list                    # [(physical check, passed)]
    derived: dict
    distance: float                 # to the nearest training simulation, in the scaled input space
    isolation: float                # share of training simulations that are at least that isolated
    model_md5: str

    def interval(self, key):
        return (None, None, None) if self.bounds is None else self.bounds[key]

    @property
    def consistency(self):
        """Absolute difference between direct and rebuilt PCE in points. A diagnostic, not an uncertainty."""
        return abs(self.outputs[DIRECT] - self.outputs[REBUILT])

    @property
    def plausible(self):
        return all(ok for _, ok in self.checks)

    @property
    def domain_text(self):
        return DOMAIN[self.domain]

    @property
    def export_problems(self):
        """Reasons why a SCAPS model cannot be written. Extrapolation is not one of them: it is only marked."""
        x = self.config.inputs
        found = [f"{BY_KEY[k].name}: {m}" for k in BY_KEY for m in [check_range(k, x[k], x[k])] if m]
        lo, hi = GAP_FOR_ABSORPTION
        if not lo <= x[GAP] <= hi:
            found.append(f"The reference absorption table cannot be moved to a band gap of {x[GAP]:g} eV.")
        return found

    def facts(self):
        """Everything as plain data, for the manifest."""
        c = self.config
        return {"candidate_id": c.id, "name": c.name, "origin": c.origin, "study_id": c.study or None, "candidate_number": c.candidate, "evaluated_again": c.evaluated_again,
                "model": {"kind": "Gaussian Process, four estimators", "source_md5": self.model_md5},
                "inputs": {p.key: {"value": c.inputs[p.key], "unit": p.unit} for p in PARAMETERS}, "derived": {k: float(v) for k, v in self.derived.items()},
                "band_gap_from_composition_eV": float(band_gap(c.inputs["Se_x"])),
                "predictions": {k: {"value": v, **({} if self.bounds is None else dict(zip(("standard_deviation", "lower", "upper"), map(float, self.bounds[k]))))} for k, v in self.outputs.items()},
                "interval_level": None if self.bounds is None else DEFAULT_LEVEL, "pce_used_for_ranking": REBUILT, "pce_consistency_points": self.consistency,
                "prediction_domain": {"class": self.domain_text, "reasons": self.reasons}, "physical_checks": {t: bool(ok) for t, ok in self.checks}}


_support = {}


def support(model):
    if model.source_md5 not in _support:
        _support[model.source_md5] = Support(model)
    return _support[model.source_md5]


def evaluate(config, model, level=DEFAULT_LEVEL):
    X = config.table()
    Y = model.predict(X)
    y, x = {k: float(v) for k, v in Y.iloc[0].items()}, config.inputs
    checks = [("Voc is positive and below the band gap", 0 < y["Voc_V"] < x[GAP]), ("FF is between 0 and 90%", 0 < y["FF_pct"] < 90),
              (f"Direct and rebuilt PCE differ by at most {MAX_PCE_GAP:g} points", abs(y[DIRECT] - y[REBUILT]) <= MAX_PCE_GAP),
              ("All physical limits together, including the photon limit of Jsc and the efficiency limit", bool(physically_plausible(X, Y)[0]))]
    domain, (distance, isolation) = int(classify(X)[0]), support(model)(X)
    bounds = {k: tuple(float(v[0]) for v in b) for k, b in intervals(model, X, Y, level).items()} if available(model) else None
    return Result(config, y, bounds, domain, [] if domain == IN_DOMAIN else domain_reasons(x), checks, derive(X).iloc[0].to_dict(), float(distance[0]), float(isolation[0]), model.source_md5)


def from_candidate(run, row, name=None, origin="Optimisation"):
    """A candidate of a study with the exact sampled inputs."""
    return Configuration(run.inputs.iloc[row].to_dict(), name or f"Candidate {row + 1:,}", f"{origin}, study {run.id}", run.id, int(row) + 1)


def from_inputs(inputs, name, origin, run=None, evaluated_again=False):
    return Configuration(dict(inputs), name, origin + (f", study {run.id}" if run else ""), run.id if run else "", None, evaluated_again)


def single_csv(result):
    """One configuration as a table: inputs, derived quantities and predictions."""
    from .scaps_export import parameter_files
    parts = parameter_files(result.config, result)
    head = (f"# SOLVANTA single prediction\n# Configuration {result.config.id}: {result.config.name}\n# Origin: {result.config.origin}\n# Prediction domain: {result.domain_text}\n"
            f"# Difference between direct and rebuilt PCE: {result.consistency:.3f} points\n# Machine-learning prediction of a simulated (SCAPS-1D) cell, not a measurement\n")
    text = lambda b: b.decode("utf-8-sig")
    return (head + "# Inputs and derived quantities\n" + text(parts["inputs.csv"]) + "# Predictions\n" + text(parts["predictions.csv"])).encode("utf-8-sig")


def facts_json(result):
    return json.dumps(result.facts(), indent=1, ensure_ascii=False).encode("utf8")
