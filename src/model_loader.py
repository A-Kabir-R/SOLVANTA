"""Load the four trained Gaussian Process estimators (one each for Voc, Jsc, FF and PCE)."""
import json
from pathlib import Path

import numpy as np

from .parameters import BY_KEY, GAP, MODEL_GAP, OUTPUTS
from .prediction import FourOutputModel, GaussianProcessEstimator

MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "gaussian_process.npz"
UNCERTAINTY_FILE = MODEL_FILE.with_name("uncertainty.json")


def load_uncertainty(source_md5, path=UNCERTAINTY_FILE):
    """Noise levels and interval factors, or None if the file is missing or belongs to another model."""
    if not Path(path).exists():
        return None
    facts = json.loads(Path(path).read_text(encoding="utf8"))
    return facts if facts["source_md5"] == source_md5 and facts["columns"][:4] == [o.key for o in OUTPUTS] else None


def load_model(path=MODEL_FILE, uncertainty=UNCERTAINTY_FILE):
    """Read the numbers of the trained model. The files hold plain numbers, no Python objects, so loading cannot run code.

    Without the second file the predictions are the same, but there are no uncertainties."""
    if not Path(path).exists():
        raise FileNotFoundError(f"The trained model file is missing: {path}")
    with np.load(path, allow_pickle=False) as f:
        m = {k: f[k] for k in f.files}
    inputs, outputs = [str(v) for v in m["inputs"]], [str(v) for v in m["outputs"]]
    if set(inputs) != set(BY_KEY) - {GAP} | {MODEL_GAP} or outputs != [o.key for o in OUTPUTS] or set(m["log10_inputs"]) != {k for k, p in BY_KEY.items() if p.log}:
        raise ValueError("The model file does not have the inputs and outputs this application expects.")
    facts = load_uncertainty(str(m["source_md5"]), uncertainty)
    extra = [{} if facts is None else {"noise": facts["noise"][j], "jitter": facts["jitter"][j]} for j in range(len(outputs))]
    estimators = {name: GaussianProcessEstimator(
        points=m["train_points"], weights=m["weights"][:, j], signal=float(m["signal"][j]), length_scales=m["length_scales"][j], nu=float(m["nu"][j]),
        mean=float(m["output_mean"][j] + m["output_scale"][j] * m["gp_mean"][j]), scale=float(m["output_scale"][j] * m["gp_scale"][j]), **extra[j])
        for j, name in enumerate(outputs)}
    return FourOutputModel(estimators, inputs, set(m["log10_inputs"].tolist()), m["input_mean"], m["input_scale"], str(m["source_md5"]), facts)
