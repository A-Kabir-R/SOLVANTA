"""Write models/gaussian_process.npz from the trained research model. Nothing is trained here.

The research file (Gaussian_Process.joblib, 66 MB) mostly holds matrices that are only needed for training. A prediction needs
the scaled training inputs, one weight per training point and output, and the kernel settings. This script copies those numbers.
It only reads the research folder. Run it with the Python environment of the research project:

    python tools/export_model.py "path/to/07_Multi_Output_ML_Integration"
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent.parent / "models"


def write_reference(model, inputs, rows=300):
    """Predictions of the original model for random inputs, a third of them outside the trained ranges. The tests compare with these."""
    import pandas as pd
    sys.path.insert(0, str(OUT.parent))
    from src.parameters import BY_KEY, GAP_MARGIN, MODEL_GAP
    rng, table = np.random.default_rng(1), {}
    for k in inputs:
        u = rng.uniform(0, 1, rows)
        low, high, log = (-GAP_MARGIN, GAP_MARGIN, False) if k == MODEL_GAP else (BY_KEY[k].low, BY_KEY[k].high, BY_KEY[k].log)
        lo, hi = np.log10([low, high]) if log else (low, high)
        u[: rows // 3] = u[: rows // 3] * 1.1 - 0.05
        v = lo + u * (hi - lo)
        table[k] = 10 ** v if log else v
    X = pd.DataFrame(table)
    X[list(model.outputs_)] = model.predict(X[inputs])
    X.to_csv(OUT.parent / "tests" / "reference_predictions.csv", index=False, float_format="%.17g", lineterminator="\n")


def main(research):
    sys.path.insert(0, str(research / "02_Python_Scripts"))     # the joblib file needs the classes defined there
    import joblib
    source = research / "03_Trained_Models" / "Gaussian_Process.joblib"
    md5 = hashlib.md5(source.read_bytes()).hexdigest()
    recorded = json.loads((research / "03_Trained_Models" / "configurations.json").read_text(encoding="utf8"))["models"]["Gaussian Process"]
    if md5 != recorded["md5"]:
        raise SystemExit("The model file does not match the checksum recorded by the research project.")

    model = joblib.load(source)
    gps = [e.model_ for e in model.estimators_]
    log10, linear = (list(t[2]) for t in model.prep_.named_steps["log"].transformers_)
    scaler = model.prep_.named_steps["scale"]
    assert all(np.array_equal(g.X_train_, gps[0].X_train_) for g in gps) and log10 + linear == recorded["inputs"]

    np.savez_compressed(
        OUT / "gaussian_process.npz",
        inputs=np.array(log10 + linear), log10_inputs=np.array(log10), outputs=np.array(model.outputs_),
        input_mean=scaler.mean_, input_scale=scaler.scale_, output_mean=model.scale_.mean_, output_scale=model.scale_.scale_,
        train_points=gps[0].X_train_,
        weights=np.column_stack([g.alpha_ for g in gps]),
        signal=np.array([g.kernel_.k1.k1.constant_value for g in gps]),
        length_scales=np.array([g.kernel_.k1.k2.length_scale for g in gps]),
        nu=np.array([g.kernel_.k1.k2.nu for g in gps]),
        gp_mean=np.array([float(g._y_train_mean) for g in gps]), gp_scale=np.array([float(g._y_train_std) for g in gps]),
        source_md5=np.array(md5))
    write_reference(model, log10 + linear)
    print("written:", OUT / "gaussian_process.npz", (OUT / "gaussian_process.npz").stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
