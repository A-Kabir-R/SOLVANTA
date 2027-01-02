"""How far a prediction may be from SCAPS. This says nothing about the assumed inputs, about SCAPS itself or about a real cell.

Standard deviations come from the trained Gaussian processes. For the rebuilt PCE they are propagated to first order through Voc x Jsc x FF with
the correlation of the cross-validation errors. An interval is  prediction ± factor x standard deviation, where the factor is the quantile of
|error| / standard deviation in Group C (split conformal calibration). Its coverage was measured on other simulations.
"""
import numpy as np
import pandas as pd

from .parameters import REBUILT

LEVELS = (0.80, 0.90, 0.95)
DEFAULT_LEVEL = 0.90
LIMITS = {"FF_pct": 100.0}


def available(model):
    return model.uncertainty is not None


def deviations(model, X, Y):
    """Standard deviations of Voc, Jsc, FF, direct PCE and rebuilt PCE. Y: the predictions for X."""
    S = model.deviations(X)
    parts = contributions(S, Y)
    S[REBUILT] = np.sqrt(np.einsum("ij,jk,ik->i", parts, np.array(model.uncertainty["error_correlation"]), parts))
    return S


def contributions(S, Y):
    """Change of the rebuilt PCE in points for one standard deviation of Voc, Jsc and FF, one column each."""
    v, j, f = (Y[k].to_numpy() for k in ("Voc_V", "Jsc_mAcm2", "FF_pct"))
    return np.column_stack([j * f, v * f, v * j]) / 100 * S.iloc[:, :3].to_numpy()


def factor(model, key, level=DEFAULT_LEVEL):
    return model.uncertainty["factors"][f"{level:.2f}"][model.uncertainty["columns"].index(key)]


def coverage(model, group, key, level=DEFAULT_LEVEL):
    """Share of SCAPS results inside the interval, measured on simulations that were not used for the calibration."""
    return model.uncertainty["coverage"][group][f"{level:.2f}"][model.uncertainty["columns"].index(key)]


def intervals(model, X, Y, level=DEFAULT_LEVEL):
    """{output: (standard deviation, lower bound, upper bound)} as arrays."""
    S = deviations(model, X, Y)
    found = {}
    for k in S:
        half = factor(model, k, level) * S[k].to_numpy()
        found[k] = (S[k].to_numpy(), np.maximum(Y[k].to_numpy() - half, 0), np.minimum(Y[k].to_numpy() + half, LIMITS.get(k, np.inf)))
    return found


def lower_bounds(model, X, Y, key, rows, level=DEFAULT_LEVEL, top=1, block=256):
    """The 'top' rows with the largest lower bound of output 'key', best first, and the number of rows that were checked. Exact, although only some rows
    need a standard deviation: rows are checked in the order of their prediction until even the smallest possible standard deviation could not lift
    the next one into the list. Ties: the higher prediction, then the lower candidate number."""
    q = factor(model, key, level)
    smallest = 0.0 if key == REBUILT else model.estimators[key].scale * np.sqrt(model.estimators[key].noise)
    order = rows[np.argsort(-Y[key].to_numpy()[rows], kind="stable")]
    found, checked = pd.DataFrame(), 0
    for i in range(0, len(order), block):
        part = order[i:i + block]
        mean = Y[key].to_numpy()[part]
        if len(found) >= top and mean[0] - q * smallest <= found.Lower.iloc[top - 1]:
            break
        s = deviations(model, X.iloc[part], Y.iloc[part])[key].to_numpy()
        found = pd.concat([found, pd.DataFrame({"Row": part, "Prediction": mean, "Deviation": s, "Lower": mean - q * s})], ignore_index=True)
        found = found.iloc[np.argsort(-found.Lower.to_numpy(), kind="stable")]
        checked += len(part)
    return found.head(top).reset_index(drop=True), checked


def highest_lower_bound(model, X, Y, key, rows, level=DEFAULT_LEVEL, block=256):
    """Row with the largest lower bound of output 'key', the bound and the number of rows that were checked."""
    found, checked = lower_bounds(model, X, Y, key, rows, level, 1, block)
    return int(found.Row[0]), float(found.Lower[0]), checked
