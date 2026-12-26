"""Load the four trained Gaussian Process estimators (one each for Voc, Jsc, FF and PCE)."""
from pathlib import Path

import numpy as np

from .parameters import BY_KEY, GAP, MODEL_GAP, OUTPUTS
from .prediction import FourOutputModel, GaussianProcessEstimator

MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "gaussian_process.npz"


def load_model(path=MODEL_FILE):
    """Read the numbers of the trained model. The file holds plain arrays, no Python objects, so loading cannot run code."""
    if not Path(path).exists():
        raise FileNotFoundError(f"The trained model file is missing: {path}")
    with np.load(path, allow_pickle=False) as f:
        m = {k: f[k] for k in f.files}
    inputs, outputs = [str(v) for v in m["inputs"]], [str(v) for v in m["outputs"]]
    if set(inputs) != set(BY_KEY) - {GAP} | {MODEL_GAP} or outputs != [o.key for o in OUTPUTS] or set(m["log10_inputs"]) != {k for k, p in BY_KEY.items() if p.log}:
        raise ValueError("The model file does not have the inputs and outputs this application expects.")
    estimators = {name: GaussianProcessEstimator(
        points=m["train_points"], weights=m["weights"][:, j], signal=float(m["signal"][j]), length_scales=m["length_scales"][j], nu=float(m["nu"][j]),
        mean=float(m["output_mean"][j] + m["output_scale"][j] * m["gp_mean"][j]), scale=float(m["output_scale"][j] * m["gp_scale"][j]))
        for j, name in enumerate(outputs)}
    return FourOutputModel(estimators, inputs, set(m["log10_inputs"].tolist()), m["input_mean"], m["input_scale"], str(m["source_md5"]))
