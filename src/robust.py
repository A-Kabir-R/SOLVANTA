"""Designs that stay good when inputs are uncertain.

Scenario variability (this file) is the spread of the predictions when uncertain inputs take other values inside their ranges. It is not the prediction
error of the model (src/uncertainty.py), and the ranges are assumptions of the researcher, not measured probability distributions.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .analysis import Unavailable, supported_space
from .optimisation import pareto_rows
from .parameters import GAP, REBUILT, TARGETS
from .uncertainty import available, deviations
from .validation import classify, physically_plausible

DESIGNS, SCENARIOS = 128, 64
DEFAULT_DESIGN = ("Se_x", GAP, "Thickness_um")
TOLERANCE_STEP = 0.10           # of the range of each input, for the tolerance of one candidate
TOLERANCE_SCENARIOS, TOLERANCE_PERCENTILE = 32, 10

# criterion: (name, unit, better when higher)
CRITERIA = {"mean": ("Mean PCE", "%", True), "p10": ("10th percentile of PCE", "%", True), "worst": ("Lowest PCE", "%", True), "sd": ("Spread of PCE (standard deviation)", "points", False),
            "sigma": ("Model uncertainty of PCE (mean standard deviation)", "points", False), "Voc_V": ("Mean Voc", "V", True), "Jsc_mAcm2": ("Mean Jsc", "mA/cm²", True), "FF_pct": ("Mean FF", "%", True)}


@dataclass
class Robust:
    design_inputs: list
    uncertain_inputs: list
    designs: pd.DataFrame           # inputs of every design; the uncertain columns are placeholders
    scenarios: pd.DataFrame
    table: pd.DataFrame             # one row per design, one column per criterion
    pareto: np.ndarray
    chosen: int                     # smallest largest shortfall
    criteria: list
    left_out: int
    predictions: int


def _sobol(d, n, seed):
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The balance properties", category=UserWarning)
        return qmc.Sobol(d, scramble=True, rng=np.random.default_rng(seed)).random(n)


def choose(T, criteria):
    """Pareto set and balanced design. Each criterion is scaled to 0 (best design) ... 1 (worst design) because spreads have no natural percentage;
    the balanced design has the smallest largest value, without weights."""
    V = np.column_stack([T[c] * (1 if CRITERIA[c][2] else -1) for c in criteria])
    front = pareto_rows(V)
    width = np.ptp(V, axis=0)
    loss = (V.max(0) - V) / np.where(width > 0, width, 1)
    return front, int(front[np.lexsort((loss[front].sum(1), loss[front].max(1)))[0]])


def evaluate(run, design_inputs, criteria=("mean", "p10"), designs=DESIGNS, scenarios=SCENARIOS):
    """Every design meets the same scenarios. design_inputs: what the researcher can decide; the other inputs with a range are uncertain."""
    space = supported_space(run)
    decide = [k for k in space.variable if k in design_inputs]
    uncertain = [k for k in space.variable if k not in design_inputs]
    if not decide:
        raise Unavailable("None of the chosen design inputs has a range in this study, so there is only one design.")
    if not uncertain:
        raise Unavailable("Every input with a range is a design input, so nothing is uncertain. Use the normal optimisation instead.")

    def predict():
        D, S = _sobol(len(decide), designs, run.settings.seed), _sobol(len(uncertain), scenarios, run.settings.seed + 1)
        U = np.empty((designs * scenarios, len(space.variable)))
        U[:, [space.variable.index(k) for k in decide]] = np.repeat(D, scenarios, 0)
        U[:, [space.variable.index(k) for k in uncertain]] = np.tile(S, (designs, 1))
        X = space.inputs(U)
        Y = run.model.predict(X)
        ok = ((classify(X) <= run.highest_domain) & physically_plausible(X, Y)).reshape(designs, scenarios).all(0)      # the same scenarios for every design
        if ok.sum() < 8:
            raise Unavailable("Too few scenarios are physically plausible for all designs. Narrow the ranges of the uncertain inputs.")
        cube = {k: Y[k].to_numpy().reshape(designs, scenarios)[:, ok] for k in [o.key for o in TARGETS]}
        pce = cube[REBUILT]
        rank = (-pce).argsort(0).argsort(0)
        T = pd.DataFrame({"mean": pce.mean(1), "median": np.median(pce, 1), "sd": pce.std(1, ddof=1), "p10": np.percentile(pce, 10, 1), "p90": np.percentile(pce, 90, 1),
                          "worst": pce.min(1), "top": 100 * (rank < max(1, designs // 10)).mean(1), **{k: cube[k].mean(1) for k in cube if k != REBUILT}})
        if available(run.model):
            few = np.flatnonzero(ok)[:6]                        # enough for an average; the standard deviation is expensive
            rows = (np.arange(designs)[:, None] * scenarios + few).ravel()
            T["sigma"] = deviations(run.model, X.iloc[rows], Y.iloc[rows])[REBUILT].to_numpy().reshape(designs, -1).mean(1)
        return X.iloc[::scenarios].reset_index(drop=True), X.iloc[:scenarios][ok][uncertain].reset_index(drop=True), T, int((~ok).sum())

    shown, conditions, T, left_out = run.remember(("robust", tuple(decide), designs, scenarios), predict)
    criteria = [c for c in criteria if c in T]
    front, chosen = choose(T, criteria)
    return Robust(decide, uncertain, shown, conditions, T, front, chosen, criteria, left_out, designs * scenarios)


@dataclass
class Deviating:
    """Candidates whose variable inputs all deviate together. Every candidate gets the same relative deviations."""
    rows: np.ndarray                # candidates
    key: str                        # output that is judged
    step: float                     # largest deviation as a share of the range
    seed: int
    space: object
    unit: np.ndarray                # nominal position of each variable input in its range, 0 to 1
    shift: np.ndarray               # deviations, scenarios x variable inputs
    inputs: pd.DataFrame            # all scenarios of the first candidate, then of the second one, ...
    outputs: pd.DataFrame
    values: np.ndarray              # output 'key', candidates x scenarios

    @property
    def low(self):
        return np.percentile(self.values, TOLERANCE_PERCENTILE, axis=1)

    def of(self, row):
        """(inputs, outputs) of the scenarios of one candidate."""
        n, i = len(self.shift), int(np.flatnonzero(self.rows == row)[0])
        return self.inputs.iloc[i * n:(i + 1) * n], self.outputs.iloc[i * n:(i + 1) * n]


def deviating(run, rows, key, step=TOLERANCE_STEP, scenarios=TOLERANCE_SCENARIOS):
    """Predictions when all variable inputs of a candidate deviate together by up to 'step' of their range. A deviation beyond the range stops at its edge."""
    space, seed = supported_space(run), run.settings.seed + 2
    shift = (2 * _sobol(len(space.variable), scenarios, seed) - 1) * step
    U = space.unit(run.inputs.iloc[rows])
    X = space.inputs(np.clip(U[:, None] + shift, 0, 1).reshape(-1, U.shape[1]))
    Y = run.model.predict(X)
    return Deviating(np.asarray(rows), key, step, seed, space, U, shift, X, Y, Y[key].to_numpy().reshape(len(rows), scenarios))


def tolerance(run, rows, key, step=TOLERANCE_STEP, scenarios=TOLERANCE_SCENARIOS):
    """10th percentile of output 'key' over the deviating scenarios, for each row."""
    return deviating(run, rows, key, step, scenarios).low
