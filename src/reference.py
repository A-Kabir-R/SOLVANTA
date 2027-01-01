"""Existing SCAPS results of the research project, for comparison only. The file is optional: without it the comparisons are switched off.

They are never used to choose a model or a candidate, and SCAPS is never started."""
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .parameters import DIRECT, GAP, OUTPUTS, PARAMETERS, REBUILT, band_gap

FILE = Path(__file__).resolve().parent.parent / "data" / "scaps_results.csv"
IMPORTANCE = FILE.parent.parent / "models" / "research_importance.csv"
INPUTS = [p.key for p in PARAMETERS]
GROUPS = {"Benchmark": ("996 separate cells", "Held out. Random cells inside the trained ranges, simulated after the model was finished and scored once."),
          "C": ("Group C, inside the trained ranges", "Not used for training. Used here to scale the prediction intervals, and examined in earlier rounds of the project."),
          "E": ("Group E, three films under 64 conditions", "Not used for training. 64 matched conditions for each film, so not 192 independent cells."),
          "A": ("Group A, controlled series", "Not used for training. Regular grid of selenium content, thickness and lifetime."),
          "D_thickness": ("Group D, thickness 3.3 to 4 µm", "Extrapolation test."), "D_lifetime": ("Group D, lifetime 50 to 200 ns", "Extrapolation test."),
          "D_doping": ("Group D, doping above 3 × 10¹⁶ cm⁻³", "Extrapolation test. The reason why such candidates are never recommended."),
          "D_joint": ("Group D, all three together", "Extrapolation test.")}


@cache
def results():
    """All SCAPS results, or None if the file is not there."""
    if not FILE.exists():
        return None
    t = pd.read_csv(FILE, keep_default_na=False)
    t[REBUILT] = t[DIRECT]                  # SCAPS has one efficiency; both predictions are compared with it
    return t


def group(name):
    t = results()
    if t is None:
        return None
    return t[t.Variant == name] if name.startswith("D_") else t[t.Dataset_Group == name]


@cache
def _scores(model_id, name):
    model, q = _models[model_id], group(name)
    P, rows = model.predict(q[INPUTS].reset_index(drop=True)), []
    for k in [o.key for o in OUTPUTS] + [REBUILT]:
        y, e = q[k].to_numpy(float), P[k].to_numpy() - q[k].to_numpy(float)
        rows.append({"Output": k, "Rows": len(q), "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), "Bias": e.mean()})
    return pd.DataFrame(rows), P


_models = {}


def compare(model, name):
    """(scores of every output, predictions) for one group of SCAPS results. Bias: prediction minus SCAPS."""
    _models[id(model)] = model
    return _scores(id(model), name)


def matches(base, key, tolerance=1e-6):
    """SCAPS results whose inputs equal the configuration 'base' ({input: value}) in everything except 'key'. Usually there are none."""
    t = results()
    if t is None:
        return None
    ok = np.ones(len(t), bool)
    for p in PARAMETERS:
        if p.key == key:
            continue
        width = (np.log10(p.high / p.low) if p.log else p.high - p.low)
        a, b = (np.log10(v) if p.log else v for v in (t[p.key].to_numpy(float), float(base[p.key])))
        if p.key == GAP and key == "Se_x":                          # the gap moves with the composition
            a, b = t[GAP].to_numpy() - band_gap(t.Se_x.to_numpy()), base[GAP] - band_gap(base["Se_x"])
        ok &= np.abs(a - b) <= tolerance * width
    return t[ok].sort_values(key)


@cache
def research_importance():
    return pd.read_csv(IMPORTANCE) if IMPORTANCE.exists() else None
