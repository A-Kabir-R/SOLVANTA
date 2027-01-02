"""Which inputs matter inside this study: variance-based indices and Shapley values of the trained model.

Both treat the inputs as independent and evenly spread over the ranges of the study, each on its own scale. They describe the trained model inside these
ranges. They do not prove physical causes and they are not a test against SCAPS.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .analysis import Unavailable, references, supported_space
from .parameters import BY_KEY, TARGETS

TARGET_KEYS = [o.key for o in TARGETS]
BASE_POINTS = 1024          # design points for the indices of single inputs
PAIR_POINTS = 128           # and for the pairs
EXPLAINED, PATHS = 80, 16   # candidates and random paths of the SHAP summary
LOCAL_PATHS = 256
FEW = 5                     # a group with fewer candidates is marked as uncertain


# --- general methods: f takes points of the unit cube (rows) and returns one column per output ----------------------------------------------------------

def _design(k, n, seed):
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The balance properties", category=UserWarning)
        points = qmc.Sobol(2 * k, scramble=True, rng=np.random.default_rng(seed)).random(n)
    return points[:, :k], points[:, k:]


def _swapped(A, B):
    """k blocks: A with column i taken from B."""
    blocks = np.repeat(A[None], A.shape[1], 0)
    for i in range(A.shape[1]):
        blocks[i, :, i] = B[:, i]
    return blocks


def variance_indices(f, k, n=BASE_POINTS, seed=0, resamples=200):
    """First-order and total Sobol indices from a Saltelli design, with 90% bootstrap ranges.

    First order: Saltelli 2010, total order: Jansen. Both have small errors for weak inputs. Evaluations: n(k + 2).
    Returns {'first', 'total', each with '_low' and '_high'}: arrays (inputs, outputs); 'variance' of each output; 'evaluations'."""
    A, B = _design(k, n, seed)
    Y = np.asarray(f(np.concatenate([A, B, _swapped(A, B).reshape(-1, k)])))
    fA, fB, fAB = Y[:n], Y[n:2 * n], Y[2 * n:].reshape(k, n, -1)
    V = Y[:2 * n].var(0)
    V = np.where(V > 0, V, np.nan)
    first = (fB - Y[:2 * n].mean(0)) * (fAB - fA) / V           # one term per design point; the index is their mean
    total = (fA - fAB) ** 2 / (2 * V)
    return {"variance": V, "evaluations": len(Y), **_with_range("first", first, seed, resamples), **_with_range("total", total, seed, resamples)}


def interaction_indices(f, k, n=PAIR_POINTS, seed=0, resamples=200):
    """Total interaction index of every pair: the share of the variance that comes from interactions containing both inputs (Liu and Owen 2006).

    Zero if, and only if, the two inputs act independently of each other. Evaluations: n(1 + k + k(k - 1)/2)."""
    A, B = _design(k, n, seed)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    single = _swapped(A, B)
    double = np.repeat(A[None], len(pairs), 0)
    for row, (i, j) in enumerate(pairs):
        double[row][:, [i, j]] = B[:, [i, j]]
    Y = np.asarray(f(np.concatenate([A, single.reshape(-1, k), double.reshape(-1, k)])))
    fA, fi, fij = Y[:n], Y[n:(1 + k) * n].reshape(k, n, -1), Y[(1 + k) * n:].reshape(len(pairs), n, -1)
    V = Y[:(1 + k) * n].var(0)
    i, j = np.array(pairs).T
    terms = (fA - fi[i] - fi[j] + fij) ** 2 / (4 * np.where(V > 0, V, np.nan))
    return {"pairs": pairs, "evaluations": len(Y), **_with_range("share", terms, seed, resamples)}


def _with_range(name, terms, seed, resamples):
    """Mean over the design points (second axis) and its 5 to 95% range over bootstrap samples."""
    n = terms.shape[1]
    weights = np.random.default_rng(seed + 1).multinomial(n, np.full(n, 1 / n), size=resamples) / n
    low, high = np.percentile(np.einsum("rn,knm->rkm", weights, terms), [5, 95], axis=0)
    return {name: terms.mean(1), name + "_low": low, name + "_high": high}


def shapley(f, points, background, paths, seed=0):
    """Shapley values by random paths (permutation sampling with antithetic pairs).

    For each explained point a path starts at a random background point and takes over the values of the explained point one input at a time, in random
    order; the change of f at each step is credited to that input. The next path uses the reverse order from the same start. The values of one
    point add up exactly to f(point) minus the average of f over the background points used for it.
    Returns values (points, inputs, outputs), base (points, outputs), standard error of the values, evaluations."""
    rng = np.random.default_rng(seed)
    n, k = points.shape
    half = max(1, paths // 2)
    paths = 2 * half
    order = rng.permuted(np.tile(np.arange(k), (n * half, 1)), axis=1)
    order = np.stack([order, order[:, ::-1]], 1).reshape(-1, k)                                     # (n * paths, k)
    start = np.repeat(background[rng.integers(0, len(background), n * half)], 2, 0)
    target = np.repeat(points, paths, 0)
    steps = np.empty((len(order), k + 1, k))
    steps[:, 0] = start
    rows = np.arange(len(order))
    for s in range(k):
        steps[:, s + 1] = steps[:, s]
        steps[rows, s + 1, order[:, s]] = target[rows, order[:, s]]
    Y = np.asarray(f(steps.reshape(-1, k))).reshape(len(order), k + 1, -1)
    gain = np.empty((len(order), k, Y.shape[2]))
    gain[rows[:, None], order] = np.diff(Y, axis=1)
    gain = gain.reshape(n, half, 2, k, -1).mean(2)
    base = Y[:, 0].reshape(n, paths, -1).mean(1)
    error = gain.std(1, ddof=1) / np.sqrt(half) if half > 1 else np.full(gain.shape[:1] + gain.shape[2:], np.nan)
    return gain.mean(1), base, error, steps.shape[0] * (k + 1)


# --- the same for a study -----------------------------------------------------------------------------------------------------------------------------

def _model(run):
    space = supported_space(run)
    return space, lambda U: run.model.predict(space.inputs(U))[TARGET_KEYS].to_numpy()


def variance_shares(run):
    def calculate():
        space, f = _model(run)
        return {**variance_indices(f, len(space.variable), seed=run.settings.seed), "inputs": space.variable}
    return run.remember("variance", calculate)


def interaction_shares(run):
    def calculate():
        space, f = _model(run)
        if len(space.variable) < 2:
            raise Unavailable("An interaction needs at least two inputs with a range.")
        return {**interaction_indices(f, len(space.variable), seed=run.settings.seed), "inputs": space.variable}
    return run.remember("interactions", calculate)


def variance_table(shares, output):
    """One row per input, the most important first. Percent of the variance of this output."""
    j = TARGET_KEYS.index(output)
    t = pd.DataFrame({"Input": shares["inputs"], **{f"{c}{s}": 100 * shares[c.lower() + e][:, j] for c in ("First", "Total") for s, e in (("", ""), ("_low", "_low"), ("_high", "_high"))}})
    return t.sort_values("Total", ascending=False, ignore_index=True)


def pair_table(shares, output):
    """Total interaction index of all pairs in percent of the variance, the strongest first."""
    j, keys = TARGET_KEYS.index(output), shares["inputs"]
    t = pd.DataFrame([(keys[a], keys[b]) for a, b in shares["pairs"]], columns=["Input 1", "Input 2"])
    for c, s in (("Share", "share"), ("Low", "share_low"), ("High", "share_high")):
        t[c] = 100 * shares[s][:, j]
    return t.sort_values("Share", ascending=False, ignore_index=True)


@dataclass
class Explanation:
    inputs: list
    X: pd.DataFrame             # the explained configurations
    U: np.ndarray               # the same in the unit cube of the study, for the colours
    values: np.ndarray          # (configurations, inputs, outputs)
    base: np.ndarray            # (configurations, outputs): average of the background
    error: np.ndarray
    prediction: np.ndarray
    background: int
    paths: int
    evaluations: int

    def importance(self, output):
        j = TARGET_KEYS.index(output)
        return pd.DataFrame({"Input": self.inputs, "Mean absolute SHAP": np.abs(self.values[:, :, j]).mean(0)}).sort_values("Mean absolute SHAP", ascending=False, ignore_index=True)

    def table(self, output):
        """Long table: one row per configuration and input."""
        j, n = TARGET_KEYS.index(output), len(self.X)
        return pd.DataFrame({"Configuration": np.repeat(np.arange(1, n + 1), len(self.inputs)), "Input": self.inputs * n, "Value": self.X[self.inputs].to_numpy().ravel(),
                             "Position": self.U.ravel(), "SHAP": self.values[:, :, j].ravel()})


def grouped(run, output, key, second=None):
    """SHAP values of one input, averaged in groups: low, medium and high third of its range and of the range of a second input, each on its own scale.

    Both inputs are needed. The contributions of an input are measured from the average of the study, so over its whole range they cancel out nearly to zero,
    whatever the second input is. One row for each pair of groups, also for empty ones."""
    e, ranges = explain(run), supported_space(run).ranges
    def third(k):
        f = np.log10 if BY_KEY[k].log else np.asarray
        lo, hi = (float(f(v)) for v in ranges[k])
        edges = lo + np.arange(4) / 3 * (hi - lo)
        return np.clip(np.searchsorted(edges, f(e.X[k].to_numpy(float)), side="right") - 1, 0, 2), 10 ** edges if BY_KEY[k].log else edges
    values = e.values[:, e.inputs.index(key), TARGET_KEYS.index(output)]
    (a, edges), (b, limits) = third(key), third(second) if second else (np.zeros(len(values), int), [np.nan] * 4)
    rows = []
    for j in range(3 if second else 1):
        for i in range(3):
            v = values[(a == i) & (b == j)]
            rows.append({"Group": i, "From": edges[i], "To": edges[i + 1], "Second_group": j, "Second_from": limits[j], "Second_to": limits[j + 1],
                         "Mean": v.mean() if len(v) else np.nan, "Median": np.median(v) if len(v) else np.nan, "Candidates": len(v)})
    return pd.DataFrame(rows)


def explain(run, X=None, paths=None):
    """Shapley values of some configurations. Background: the representative candidates of the study. X None: a summary of the study itself."""
    def calculate():
        space, f = _model(run)
        background = space.unit(references(run, 256))
        rows = references(run, 256 + EXPLAINED).iloc[256:] if X is None else X
        if not len(rows):
            rows = references(run, EXPLAINED)
        rows = rows.reset_index(drop=True)
        U, n = space.unit(rows), paths or (PATHS if X is None else LOCAL_PATHS)
        values, base, error, evaluations = shapley(f, U, background, n, seed=run.settings.seed)
        return Explanation(space.variable, rows, U, values, base, error, run.model.predict(rows)[TARGET_KEYS].to_numpy(), len(background), n, evaluations)
    return run.remember(("shap", None if X is None else tuple(map(tuple, X.to_numpy().round(12))), paths), calculate)
