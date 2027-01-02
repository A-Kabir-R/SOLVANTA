"""Response curves and two-input maps of a study: what the trained model predicts when one or two inputs change.

One function, respond(), is behind all curves:
  one configuration                   one-at-a-time sensitivity
  many candidates of the study        one curve each (ICE) and their average (partial dependence, PDP)
  the same with a second input held   conditional curves, a slice through the two-input partial dependence
All of it is extra inference with the existing model. Nothing is trained, and SCAPS is not started.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .parameters import BY_KEY, DIRECT, GAP, OUTPUT_BY_KEY, PARAMETERS, TARGETS
from .sampling import gap_limits, scale
from .validation import MAY_EXTRAPOLATE, TESTED_BEYOND, classify, physically_plausible

REFERENCES = 150                # candidates behind an average curve
CURVE_POINTS, MAP_POINTS = 41, 21
MAP_REFERENCES = 40
NEAR_OPTIMUM = 1.0              # percent: values this close to the maximum count as practically equal
COLUMNS = [o.key for o in TARGETS] + [DIRECT]
PRIORITY_PAIRS = (("Thickness_um", "Lifetime_ns"), ("Thickness_um", "NA_cm3"), ("Lifetime_ns", "Mu_p_cm2Vs"), ("Se_x", "Thickness_um"), ("Se_x", "Lifetime_ns"),
                  ("NA_cm3", "Back_barrier_eV"), ("CBO_eV", "S_interface_cms"))


class Unavailable(ValueError):
    """This analysis has no meaning for this study. The message says why."""


class Space:
    """The ranges of a study as a unit cube, on the scale on which each input is sampled.

    The band gap is a position between the limits that fit the selenium content, so changing the selenium content also moves the gap."""

    def __init__(self, ranges):
        self.ranges = ranges
        self.variable = [p.key for p in PARAMETERS if ranges[p.key][0] < ranges[p.key][1]]

    def inputs(self, U):
        """U: one column for each variable input. Fixed inputs are added."""
        full = np.full((len(U), len(PARAMETERS)), 0.5)
        full[:, [i for i, p in enumerate(PARAMETERS) if p.key in self.variable]] = U
        return scale(full, self.ranges)

    def unit(self, X):
        columns = []
        for k in self.variable:
            lo, hi = self.ranges[k]
            v = X[k].to_numpy(float)
            if k == GAP:
                lo, hi = gap_limits(X.Se_x.to_numpy(float), lo, hi)
            if BY_KEY[k].log:
                v, lo, hi = np.log10(v), np.log10(lo), np.log10(hi)
            width = np.asarray(hi - lo, float)
            columns.append(np.clip(np.where(width > 0, (v - lo) / np.where(width > 0, width, 1), 0.5), 0, 1))
        return np.column_stack(columns)

    def replace(self, X, key, values, held=None):
        """X with other values of one input. With the selenium content the band gap keeps its position between its limits, unless the band gap is held."""
        new = X.copy()
        new[key] = values
        if key == "Se_x" and held != GAP:
            old, now = (gap_limits(t.Se_x.to_numpy(float), *self.ranges[GAP]) for t in (X, new))
            width = old[1] - old[0]
            position = np.where(width > 0, (X[GAP].to_numpy() - old[0]) / np.where(width > 0, width, 1), 0.5)
            new[GAP] = now[0] + position * (now[1] - now[0])
        return new


def space_of(run):
    """All entered ranges, also the parts outside the domain."""
    return run.remember("space", lambda: Space(run.settings.ranges()))


def supported_space(run):
    """The part of the study that the model supports, as a box: trained ranges, plus one tested extension if the researcher accepted it.
    Influence and robustness are calculated here because these methods need a complete box."""
    def build():
        found, stretched = {}, False
        for k, (lo, hi) in run.settings.ranges().items():
            p = BY_KEY[k]
            top = p.high
            if run.settings.allow_extrapolation and k in MAY_EXTRAPOLATE and hi > p.high * (1 + 1e-9) and not stretched:
                top, stretched = TESTED_BEYOND[k][0], True
            if lo > top * (1 + 1e-9) + (1e-9 if top <= 0 else 0) or hi < p.low - 1e-9 * max(1, abs(p.low)):
                raise Unavailable(f"{p.name} lies completely outside the range the model supports, so this analysis would only describe unsupported predictions.")
            found[k] = (min(max(lo, p.low), top) if lo < hi else lo, max(min(hi, top), p.low) if lo < hi else hi)
        space = Space(found)
        if not space.variable:
            raise Unavailable("No input varies inside the supported ranges.")
        test = space.inputs(np.random.default_rng(0).random((2_000, len(space.variable))))
        if (classify(test) > run.highest_domain).mean() > 0.01:
            raise Unavailable("For part of your selenium range no supported band gap lies in your band-gap range. Narrow the selenium range or widen the band-gap range.")
        return space
    return run.remember("supported space", build)


def narrowed(run):
    """Inputs whose range had to be cut to the supported part."""
    full, used = run.settings.ranges(), supported_space(run).ranges
    return [k for k in full if not np.allclose(full[k], used[k], rtol=1e-9, atol=1e-12)]


def references(run, n=REFERENCES):
    """The first n candidates that may be used. The start of a Sobol sequence covers the ranges evenly, so they represent the study."""
    rows = np.flatnonzero(run.eligible)[:n]
    if not len(rows):
        raise Unavailable("No candidate of this study lies inside the supported domain.")
    return run.inputs.iloc[rows].reset_index(drop=True)


def centre(run):
    """The middle of every range on its own scale."""
    space = space_of(run)
    return space.inputs(np.full((1, len(space.variable)), 0.5)) if space.variable else run.inputs.iloc[[0]].reset_index(drop=True)


def grid(run, key, points=CURVE_POINTS):
    lo, hi = run.settings.ranges()[key]
    values = np.geomspace(lo, hi, points) if BY_KEY[key].log else np.linspace(lo, hi, points)
    values[0], values[-1] = lo, hi
    return values


def levels(run, key, count=3, ranges=None):
    """Values for a comparison: evenly spaced between 10 and 90% of the range, on its own scale."""
    lo, hi = (ranges or run.settings.ranges())[key]
    u = np.linspace(0.1, 0.9, count)
    return 10 ** (np.log10(lo) + u * np.log10(hi / lo)) if BY_KEY[key].log else lo + u * (hi - lo)


@dataclass
class Response:
    key: str
    x: np.ndarray
    base: pd.DataFrame              # the configurations (rows) that were changed
    Y: dict                         # {output: array (configurations, grid points)}; not a number where a point is not valid
    domain: np.ndarray              # of each grid point: the best class among the configurations
    valid: np.ndarray               # number of valid configurations at each grid point
    predictions: int
    left_out: int = 0               # reference configurations that are not valid along the whole curve
    held: str = None                # input that stays at one value along the curve

    def table(self, output):
        """Average and spread over the configurations, one row per grid point. PCE was rebuilt for every configuration before averaging."""
        y = self.Y[output]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)         # a grid point without any valid configuration
                q = np.nanpercentile(y, [10, 50, 90], axis=0)
                t = pd.DataFrame({"x": self.x, "Mean": accumulated(y) if self.population_changes else np.nanmean(y, 0), "Median": q[1], "P10": q[0], "P90": q[2], "Minimum": np.nanmin(y, 0), "Maximum": np.nanmax(y, 0)})
        t["Valid"], t["Domain"] = self.valid, self.domain
        return t

    @property
    def population_changes(self):
        """True if noticeably different configurations are valid at different grid points. Then the average is accumulated from point to point."""
        used = self.valid[self.valid > 0]
        return len(used) > 0 and used.min() < 0.95 * used.max()


def respond(run, base, key, x, held=None):
    """Predict every configuration of 'base' at every value x of one input."""
    space, R, G = space_of(run), len(base), len(x)
    X = space.replace(base.loc[base.index.repeat(G)].reset_index(drop=True), key, np.tile(x, R), held)
    Y = run.model.predict(X)
    domain = classify(X)
    ok = ((domain <= run.highest_domain) & physically_plausible(X, Y)).reshape(R, G)
    return Response(key, np.asarray(x, float), base, {k: np.where(ok, Y[k].to_numpy().reshape(R, G), np.nan) for k in COLUMNS},
                    domain.reshape(R, G).min(0), ok.sum(0), R * G, held=held)


def same_population(ok):
    """ok: valid or not, configurations x grid points. Returns the configurations to average.

    A prediction fails the physical check mostly where a cell is very poor (current zero). Averaging whatever is valid at each point would therefore drop
    poor cells exactly where they are poor and bend the curve upwards. So only configurations that are valid at every supported point are averaged.
    If that leaves less than half of them (the band gap of each composition has its own range), all are kept and the change is reported."""
    complete = ok[:, ok.any(0)].all(1)
    return complete if 2 * complete.sum() >= len(ok) and complete.any() else np.ones(len(ok), bool)


def family(run, key, base=None, second=None, values=(None,), points=CURVE_POINTS):
    """Curves of input 'key', one Response for each value at which a second input is held. base: configurations (default: representative candidates).
    All curves are averages over the same configurations, so they can be compared. A band gap that is held also stays when the selenium content changes."""
    base = references(run) if base is None else base
    held = GAP if (key, second) == ("Se_x", GAP) else None                # without a comparison the gap moves with the selenium content
    name = ("family", key, points, second, tuple(values), tuple(map(tuple, base.to_numpy().round(12)[:3])), len(base), held)

    def calculate():
        x, space = grid(run, key, points), space_of(run)
        raw = [respond(run, base if second is None else space.replace(base, second, v), key, x, held) for v in values]
        if len(base) == 1:
            return raw
        keep = same_population(np.hstack([np.isfinite(r.Y[COLUMNS[0]]) for r in raw]))
        return [subset(r, keep) for r in raw]
    return run.remember(name, calculate)


def subset(r, keep):
    """The same response for some of its configurations."""
    Y = {k: y[keep] for k, y in r.Y.items()}
    return Response(r.key, r.x, r.base[keep].reset_index(drop=True), Y, r.domain, np.isfinite(Y[COLUMNS[0]]).sum(0), r.predictions, int((~keep).sum()), r.held)


def conditions(run, second, count=3):
    """Low, medium and high value of a second input: 10, 50 and 90% of its supported range, on its own scale.
    A band gap has to fit every selenium content of the study. Otherwise each condition would describe different configurations."""
    ranges = dict(supported_space(run).ranges)
    if second == GAP:
        low, high = gap_limits(np.linspace(*ranges["Se_x"], 50), *ranges[GAP])
        ranges[GAP] = (float(np.max(low)), float(np.min(high)))
        if ranges[GAP][0] >= ranges[GAP][1]:
            raise Unavailable("No band gap of this study fits all of its selenium contents, so the band gap cannot be held. Choose another conditioning input.")
    return [float(v) for v in levels(run, second, count, ranges)]


def conditional(run, key, second=None):
    """Average curves of input 'key' at a low, medium and high value of a second input. Each point uses the same configurations in all conditions.
    Conditions without any supported point are left out. Returns (held values, curves)."""
    values = conditions(run, second) if second else [None]
    def calculate():
        curves = family(run, key, None, second, values)
        ok = np.array([np.isfinite(r.Y[COLUMNS[0]]) for r in curves])                   # condition, configuration, grid point
        same = (ok | ~ok.any(1)[:, None]).all(0)
        found = []
        for v, r in zip(values, curves):
            Y = {k: np.where(same, y, np.nan) for k, y in r.Y.items()}
            found.append((v, replace(r, Y=Y, valid=np.isfinite(Y[COLUMNS[0]]).sum(0))))
        return [(v, r) for v, r in found if (r.valid > 0).sum() >= 3]
    found = run.remember(("conditional", key, second), calculate)
    if not found:
        raise Unavailable("Fewer than three points of this curve have a supported prediction.")
    return [v for v, _ in found], [r for _, r in found]


def response(run, key, base=None, points=CURVE_POINTS):
    """Curve of one input of the study."""
    return family(run, key, base, points=points)[0]


def accumulated(y):
    """Average curve if different configurations are valid at different grid points (rows: configurations, missing values allowed).

    A plain average would mix the effect of the input with the change of the population. Here the mean change between neighbouring points is taken over the
    configurations that are valid at both, and these changes are added up (the idea of accumulated local effects). The level is the best fit to all values."""
    d = y[:, 1:] - y[:, :-1]
    both = np.isfinite(d)
    step = np.where(both, d, 0).sum(0) / np.maximum(both.sum(0), 1)
    curve = np.r_[0, np.cumsum(step)]
    ok = np.isfinite(y)
    curve = curve + np.where(ok, y - curve, 0).sum() / max(ok.sum(), 1)
    return np.where(ok.any(0), curve, np.nan)


# --- reading a curve ----------------------------------------------------------------------------------------------------------------------------------

def _position(x, log):
    x = np.asarray(x, float)
    return np.log10(x) if log else x


def optimum(x, y, log=False, tolerance=NEAR_OPTIMUM):
    """Highest point of a curve, whether it lies at an end of the range, and the region within 'tolerance' percent of it. None without valid points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not np.isfinite(y).any():
        return None
    i = int(np.nanargmax(y))
    near = np.nan_to_num(y, nan=-np.inf) >= y[i] - abs(y[i]) * tolerance / 100
    low = high = i
    while low > 0 and near[low - 1]:
        low -= 1
    while high < len(x) - 1 and near[high + 1]:
        high += 1
    valid = np.flatnonzero(np.isfinite(y))
    return {"index": i, "x": float(x[i]), "value": float(y[i]), "at_edge": i in (valid[0], valid[-1]), "low": float(x[low]), "high": float(x[high]),
            "broad": bool((_position(x[high], log) - _position(x[low], log)) >= 0.25 * (_position(x[-1], log) - _position(x[0], log)))}


def crossings(x, a, b, log=False, tolerance=0.0):
    """Where curve a and curve b change their order: [{x, before, clear}]. Linear interpolation between grid points on the scale of the input.

    before: 'a' or 'b', the higher one left of the crossing. clear: the lead exceeds 'tolerance' somewhere on both sides, up to the next crossing.
    Points without a value are skipped. Curves that only touch do not cross."""
    u, d = _position(x, log), np.asarray(a, float) - np.asarray(b, float)
    keep = np.isfinite(d) & (d != 0)
    u, d = u[keep], d[keep]
    at = np.flatnonzero(np.sign(d[:-1]) != np.sign(d[1:])) if len(d) > 1 else np.array([], int)
    limits = [0, *(at + 1), len(d)]
    lead = [np.abs(d[i:j]).max() if j > i else 0 for i, j in zip(limits[:-1], limits[1:])]
    found = []
    for n, i in enumerate(at):
        root = u[i] + (u[i + 1] - u[i]) * d[i] / (d[i] - d[i + 1])
        found.append({"x": float(10 ** root if log else root), "before": "a" if d[i] > 0 else "b", "clear": bool(min(lead[n], lead[n + 1]) > tolerance)})
    return found


def shape(x, y, output, log=False):
    """What a curve does, from numbers only: direction, size, saturation and turning point."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return {"kind": "unknown"}
    u, v = _position(x, log)[ok], y[ok]
    span, size = v.max() - v.min(), OUTPUT_BY_KEY[output].typical_error
    facts = {"start": float(v[0]), "end": float(v[-1]), "range": float(span), "typical_error": size}
    if span < size:
        return {**facts, "kind": "flat"}
    top, bottom = int(v.argmax()), int(v.argmin())
    inner = lambda i: 0 < i < len(v) - 1 and min(abs(v[i] - v[0]), abs(v[i] - v[-1])) > max(0.1 * span, 0.25 * size)
    if inner(top):
        return {**facts, "kind": "peak"}
    if inner(bottom):
        return {**facts, "kind": "valley"}
    change = v[-1] - v[0]
    late = v[-1] - np.interp(u[0] + 0.75 * (u[-1] - u[0]), u, v)
    early = np.interp(u[0] + 0.25 * (u[-1] - u[0]), u, v) - v[0]
    return {**facts, "kind": "rising" if change > 0 else "falling", "levels_off": bool(abs(late) < 0.1 * span), "starts_late": bool(abs(early) < 0.1 * span)}


def turning_points(y, least):
    """Inner maxima and minima of a curve: [(index, 'maximum' or 'minimum')]. The curve has to change by at least 'least' before and after each of them."""
    found, low, high, direction = [], 0, 0, 0
    for i, v in enumerate(y):
        high, low = (i if v > y[high] else high), (i if v < y[low] else low)
        if direction >= 0 and y[high] - v >= least:
            if direction:
                found.append((high, "maximum"))
            direction, low = -1, i
        elif direction <= 0 and v - y[low] >= least:
            if direction:
                found.append((low, "minimum"))
            direction, high = 1, i
    return found


@dataclass
class Effects:
    """What one input does to one output under several conditions."""
    table: pd.DataFrame             # one row for each condition
    turns: list                     # of each condition: [{kind, x, value, before, after}], before and after: size of the change on both sides
    apart: float                    # how far the curves are from parallel. Zero if the two inputs act independently
    interval: tuple                 # all numbers refer to this part of the axis, which all conditions share
    complete: bool                  # it is the whole range that was entered
    typical_error: float

    @property
    def interaction(self):
        """'none', 'weak' or 'clear', by comparison with the typical model error. Not a statistical test."""
        return None if len(self.table) < 2 else "none" if self.apart < self.typical_error else "weak" if self.apart < 2 * self.typical_error else "clear"


def effects(curves, output, log=False):
    """Compare average curves of the same input. None if they share fewer than three points."""
    Y, x = np.array([r.table(output).Mean for r in curves]), curves[0].x
    shared = np.flatnonzero(np.isfinite(Y).all(0))
    if len(shared) < 3:
        return None
    Y, x, error = Y[:, shared], x[shared], OUTPUT_BY_KEY[output].typical_error
    rows, turns = [], []
    for r, y in zip(curves, Y):
        f, span = shape(x, y, output, log), float(np.ptp(y))
        at = [] if f["kind"] == "flat" else turning_points(y, max(0.1 * span, 0.25 * error))
        stops = [0, *(i for i, _ in at), len(y) - 1]
        turns.append([{"kind": kind, "x": float(x[i]), "value": float(y[i]), "before": float(abs(y[i] - y[a])), "after": float(abs(y[b] - y[i]))} for (i, kind), a, b in zip(at, stops, stops[2:])])
        change = y[-1] - y[0]
        ends = r.Y[output][:, shared[[0, -1]]]
        ends = ends[np.isfinite(ends).all(1)]
        rows.append({"Start": y[0], "End": y[-1], "Change": change, "Percent": 100 * change / y[0] if y[0] > 5 * error else np.nan, "Lowest": y.min(), "Lowest_at": x[y.argmin()], "Highest": y.max(), "Highest_at": x[y.argmax()],
                     "Span": span, "Flat": f["kind"] == "flat", "Levels_off": bool(f.get("levels_off")), "Starts_late": bool(f.get("starts_late")), "Share_rising": float((ends[:, 1] > ends[:, 0]).mean()) if len(ends) else np.nan, "Configurations": len(ends)})
    apart = max((float(np.ptp(a - b)) for i, a in enumerate(Y) for b in Y[:i]), default=0.0)
    return Effects(pd.DataFrame(rows), turns, apart, (float(x[0]), float(x[-1])), len(shared) == len(curves[0].x), error)


def decomposition(a, b):
    """100·ln(PCE_b / PCE_a) split into the parts of Voc, Jsc and FF, with rebuilt PCE. The parts add up exactly.
    a, b: {output: value}. None if a value is not positive, because then the logarithm does not exist."""
    keys = [o.key for o in TARGETS[:3]]
    if min(a[k] for k in keys) <= 0 or min(b[k] for k in keys) <= 0:
        return None
    parts = {k: float(100 * np.log(b[k] / a[k])) for k in keys}
    pa, pb = (np.prod([v[k] for k in keys]) / 100 for v in (a, b))
    return {"parts": parts, "total": sum(parts.values()), "points": float(pb - pa), "percent": float(100 * (pb / pa - 1))}


# --- two inputs ---------------------------------------------------------------------------------------------------------------------------------------

@dataclass
class Surface:
    keys: tuple
    x1: np.ndarray
    x2: np.ndarray
    Z: dict                         # {output: array (x2, x1)}
    domain: np.ndarray              # (x2, x1)
    valid: np.ndarray               # configurations behind each value
    base: pd.DataFrame              # the configurations behind the map
    predictions: int
    left_out: int = 0

    @property
    def references(self):
        return len(self.base)

    def best(self, output):
        """Position (row, column) of the highest value, or None."""
        z = self.Z[output]
        return None if not np.isfinite(z).any() else tuple(int(i) for i in np.unravel_index(np.nanargmax(z), z.shape))

    def joint_share(self, output):
        """Share of the variance of the map that two separate effects, one of each input, cannot explain (two-way analysis of variance).
        None if part of the map is missing."""
        z = self.Z[output]
        if not np.isfinite(z).all():
            return None
        total = ((z - z.mean()) ** 2).sum()
        left = z - z.mean(0) - z.mean(1, keepdims=True) + z.mean()
        return float((left ** 2).sum() / total) if total > 0 else 0.0

    def table(self):
        a, b = np.meshgrid(self.x1, self.x2)
        return pd.DataFrame({self.keys[0]: a.ravel(), self.keys[1]: b.ravel(), **{f"Predicted_{k}": z.ravel() for k, z in self.Z.items()},
                             "Domain": self.domain.ravel(), "Valid_configurations": self.valid.ravel()})


def pairs(run):
    """All pairs of variable inputs, those named in the research report first."""
    keys = run.settings.variable
    every = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
    first = [q for q in PRIORITY_PAIRS if q in every or q[::-1] in every]
    return first + [q for q in every if q not in first and q[::-1] not in first]


def surface(run, keys, base=None, points=None):
    """Map of two inputs. base None: averaged over representative candidates (two-input partial dependence). One row: everything else fixed."""
    average = base is None
    base = references(run, MAP_REFERENCES) if average else base
    points = points or (MAP_POINTS if average else CURVE_POINTS)
    name = ("surface", tuple(keys), points, average, tuple(base.iloc[0].round(12)), len(base))

    def calculate():
        space, (a, b) = space_of(run), (grid(run, k, points) for k in keys)
        R, G = len(base), points ** 2
        A, B = (m.ravel() for m in np.meshgrid(a, b))
        X = base.loc[base.index.repeat(G)].reset_index(drop=True)
        for k, v in sorted(zip(keys, (A, B)), key=lambda q: q[0] == GAP):       # selenium first: it also moves the band gap
            X = space.replace(X, k, np.tile(v, R))
        Y = run.model.predict(X)
        domain = classify(X)
        ok = ((domain <= run.highest_domain) & physically_plausible(X, Y)).reshape(R, G)
        keep = same_population(ok)
        ok = ok[keep]
        shape2, count = (points, points), ok.sum(0)
        mean = lambda v: (np.where(ok, v.reshape(R, G)[keep], 0).sum(0) / np.where(count > 0, count, np.nan)).reshape(shape2)
        return Surface(tuple(keys), a, b, {k: mean(Y[k].to_numpy()) for k in COLUMNS}, domain.reshape(R, G).min(0).reshape(shape2), count.reshape(shape2), base[keep].reset_index(drop=True), R * G, int((~keep).sum()))
    return run.remember(name, calculate)


# --- the sampled candidates themselves ----------------------------------------------------------------------------------------------------------------

def statistics(run):
    """Summary of the predictions over the candidates of the study."""
    Y = run.outputs[run.eligible]
    rows = {}
    for o in TARGETS:
        v = Y[o.key].to_numpy()
        q = np.percentile(v, [5, 25, 50, 75, 95]) if len(v) else [np.nan] * 5
        rows[o.key] = {"Minimum": v.min(initial=np.inf), "P5": q[0], "P25": q[1], "Median": q[2], "Mean": v.mean() if len(v) else np.nan, "P75": q[3], "P95": q[4],
                       "Maximum": v.max(initial=-np.inf), "Standard deviation": v.std(ddof=1) if len(v) > 1 else np.nan}
    return pd.DataFrame(rows).T


def correlations(run, method="spearman", most=5_000):
    """Correlation matrix of the variable inputs and the four outputs. Inputs that are sampled on a logarithmic scale are correlated on that scale."""
    keys = run.settings.variable
    rows = np.flatnonzero(run.eligible)[:most]
    if len(rows) < 3:
        raise Unavailable("Fewer than three candidates lie inside the supported domain.")
    t = run.inputs.iloc[rows][keys].copy()
    for k in keys:
        if BY_KEY[k].log:
            t[k] = np.log10(t[k])
    for o in TARGETS:
        t[o.key] = run.outputs[o.key].to_numpy()[rows]
    t = t.loc[:, t.std() > 0]
    return t.corr(method), len(rows)
