"""Checks before a run (ranges) and after it (physical limits, prediction domain, agreement of the PCE values)."""
import math

import numpy as np
from scipy.spatial import cKDTree

from .parameters import BY_KEY, GAP, GAP_MARGIN, OUTPUTS, PARAMETERS, REBUILT, TINY, band_gap

IN_DOMAIN, EXPLORATORY, UNSUPPORTED = 0, 1, 2
DOMAIN = ("In domain", "Extrapolation, exploratory only", "Unsupported")

TOLERANCE = 1e-9            # relative; absorbs rounding from unit conversion only
MAX_PCE_GAP = 1.5           # points between direct and recalculated PCE; the largest gap in the research tests was 1.52
SQ_LIMIT = 33.7             # single-junction efficiency limit under AM1.5G, %

# Largest possible photocurrent (AM1.5G, mA/cm²) for a band gap in eV, with the 60 meV allowance used for the training data
_GAP = np.arange(1.25, 1.7501, 0.05)
_J_MAX = np.array([40.49, 38.07, 36.04, 35.04, 33.32, 31.26, 29.33, 27.65, 25.85, 24.42, 22.77])

# What the research project measured outside the trained range (mean absolute PCE error in points; 0.27 inside)
TESTED_BEYOND = {
    "Thickness_um": (4.0, "up to 4 µm the average PCE error was 0.35 points"),
    "Lifetime_ns": (200.0, "up to 200 ns the average PCE error was 0.37 points"),
    "NA_cm3": (1e17, "up to 10¹⁷ cm⁻³ the average error grew from 11 to 70 mV in Voc and from 1.3 to 5.6 points in FF. These candidates are never recommended"),
}
MAY_EXTRAPOLATE = ("Thickness_um", "Lifetime_ns")       # one of these at a time may be explored up to its tested limit; the errors stayed small there


def _slack(p):
    return TOLERANCE * max(abs(p.low), abs(p.high))


def check_range(key, low, high):
    """Error message for one range in training units, or None."""
    p = BY_KEY[key]
    if low is None or high is None:
        return "Enter both a minimum and a maximum."
    if not (math.isfinite(low) and math.isfinite(high)):
        return "Both values must be ordinary numbers."
    if low > high:
        return "The minimum is larger than the maximum."
    if low < p.floor:
        return "The value must be greater than zero." if p.floor == TINY else "The minimum is below the physical limit."
    if high > p.ceiling * (1 + TOLERANCE):
        return "The maximum is above the physical limit."
    return None


def beyond_training(key, low, high):
    """Warning text if a range in training units leaves the trained range, else None."""
    p = BY_KEY[key]
    below, above = low < p.low - _slack(p), high > p.high + _slack(p)
    if not (below or above):
        return None
    if above and not below and key in TESTED_BEYOND:
        limit, note = TESTED_BEYOND[key]
        return f"Beyond the trained range. In tests {note}." if high <= limit * (1 + TOLERANCE) else "Far beyond the trained range. The model was never tested here."
    return "Beyond the trained range. The model was never tested here."


def trained_gaps(se_low, se_high):
    """Lowest and highest band gap (eV) in the training data for a range of selenium content."""
    middle = band_gap(np.linspace(se_low, se_high, 1001))
    return middle.min() - GAP_MARGIN, middle.max() + GAP_MARGIN


def gap_against_composition(se, gap):
    """Warning text if some selenium contents have no trained band gap inside the entered range, else None. Both are (low, high)."""
    middle = band_gap(np.linspace(*se, 1001))
    fits = (gap[0] <= middle + GAP_MARGIN + TOLERANCE) & (gap[1] >= middle - GAP_MARGIN - TOLERANCE)
    if fits.all():
        return None
    where = "part of your selenium range" if fits.any() else "your selenium content"
    return f"For {where}, this band gap is more than {GAP_MARGIN:g} eV away from the value calculated from the composition. The model was never tested there."


def classify(X):
    """Prediction domain of each row: IN_DOMAIN, EXPLORATORY or UNSUPPORTED.

    Exploratory: only the thickness (up to 4 µm) or only the lifetime (up to 200 ns) is above its trained range. The research project tested exactly
    these two cases and the errors stayed small. Everything else outside the ranges is unsupported, above all doping beyond 3 × 10¹⁶ cm⁻³."""
    other, stretched = np.zeros(len(X), bool), np.zeros(len(X), int)
    for p in PARAMETERS:
        v = X[p.key].to_numpy()
        above = v > p.high + _slack(p)
        if p.key in MAY_EXTRAPOLATE:
            tested = v <= TESTED_BEYOND[p.key][0] * (1 + TOLERANCE)
            stretched += above & tested
            above = above & ~tested
        other |= above | (v < p.low - _slack(p))
    other |= ~((X[GAP] - band_gap(X.Se_x)).abs().to_numpy() <= GAP_MARGIN + TOLERANCE)
    return np.where(other | (stretched > 1), UNSUPPORTED, stretched)


def domain_reasons(x):
    """Why one configuration {input: value} is not in the domain, in words. An empty list if it is."""
    reasons = [f"{p.name}: {note}" for p in PARAMETERS for note in [beyond_training(p.key, x[p.key], x[p.key])] if note]
    note = gap_against_composition((x["Se_x"],) * 2, (x[GAP],) * 2)
    return reasons + ([f"{BY_KEY[GAP].name}: {note}"] if note else [])


class Support:
    """How close a configuration is to the 2,041 training simulations, in the 12 scaled inputs the model works with. A diagnostic, not a probability."""

    def __init__(self, model):
        self.model, self.tree = model, cKDTree(model.training_points)
        self.typical = np.sort(self.tree.query(model.training_points, k=2)[0][:, 1])        # distance of each training point to its nearest neighbour

    def __call__(self, X):
        """(distance to the nearest training simulation, share of training simulations that are at least that isolated themselves)"""
        d = self.tree.query(self.model.preprocess(X))[0]
        return d, 1 - np.searchsorted(self.typical, d, side="left") / len(self.typical)


def physically_plausible(X, Y):
    """True for each prediction that respects basic physics and whose direct PCE agrees with Voc x Jsc x FF."""
    return np.logical_and.reduce(list(physical_checks(X, Y).values()))


def physical_checks(X, Y):
    """{check: True for each prediction that passes it}"""
    gap = X[GAP].to_numpy()
    voc, jsc, ff, pce = (Y[o.key].to_numpy() for o in OUTPUTS)
    with np.errstate(invalid="ignore"):
        return {"All predictions are finite numbers": np.isfinite(Y.to_numpy()).all(1), "Voc is positive and below the band gap": (voc > 0) & (voc < gap),
                "Jsc is positive and at most the photon limit of the band gap": (jsc > 0) & (jsc <= np.interp(gap, _GAP, _J_MAX)), "FF is between 0 and 90%": (ff > 0) & (ff < 90),
                f"PCE is between 0 and {SQ_LIMIT:g}%": (pce >= 0) & (pce <= SQ_LIMIT), f"Direct and rebuilt PCE differ by at most {MAX_PCE_GAP:g} points": np.abs(pce - Y[REBUILT].to_numpy()) <= MAX_PCE_GAP}
