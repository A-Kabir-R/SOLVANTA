"""Copy the numbers that the analyses need from the research project. Nothing is trained and SCAPS is not started.

    python tools/export_research_data.py "path/to/CdSeTe_Dataset Generation and ML integration" [--check]

Written files:
    models/uncertainty.json         noise levels of the four Gaussian processes, interval factors and their measured coverage
    models/research_importance.csv  importance of the inputs over the whole training range, as published in the research report
    assets/scaps/                   the SCAPS template and the CdTe absorption table used by the research project
    tests/reference_std.csv         standard deviations of the original model, for the tests
    tests/scaps_fixtures/           a few original .def and .abs files, for the tests
    data/scaps_results.csv          existing SCAPS results for comparisons. Not in the Git repository, see data/README.md

It also (with --check: only) rebuilds all 3,395 original SCAPS models with src/scaps_export.py and compares them line by line.
Run it with the Python environment of the research project.
"""
import hashlib
import json
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent.parent
LEVELS = (0.80, 0.90, 0.95)
KEYS = ["Voc_V", "Jsc_mAcm2", "FF_pct", "PCE_pct"]
FIXTURES = ("A0385", "B0001", "B2000", "C0100", "D0001", "E0001")


def deviations(model, X):
    """Standard deviation of each output as given by scikit-learn, in the units of the outputs."""
    Z = model.prep_.transform(X)
    return np.column_stack([e.model_.predict(Z, return_std=True)[1] * s for e, s in zip(model.estimators_, model.scale_.scale_)])


def rebuilt(P, S, correlation):
    """Voc x Jsc x FF / 100 and its standard deviation (first-order propagation with correlated errors)."""
    v, j, f = P[:, 0], P[:, 1], P[:, 2]
    parts = np.column_stack([j * f, v * f, v * j]) / 100 * S[:, :3]
    return v * j * f / 100, np.sqrt(np.einsum("ij,jk,ik->i", parts, correlation, parts))


def uncertainty(research, model, X_names):
    ml = research / "07_Multi_Output_ML_Integration"
    data = pd.read_csv(ml / "01_Data_Preprocessing" / "dataset_all_groups.csv", keep_default_na=False)
    data[X_names + KEYS] = data[X_names + KEYS].astype(float)
    folds = pd.read_csv(ml / "04_Cross_Validation" / "cv_predictions.csv")
    out_of_fold = folds[[f"Gaussian Process|{k}" for k in KEYS]].to_numpy()
    errors = out_of_fold - folds[KEYS].to_numpy()
    correlation = np.corrcoef(errors[:, :3].T)
    fold_rebuilt = out_of_fold[:, 0] * out_of_fold[:, 1] * out_of_fold[:, 2] / 100
    truth = folds.PCE_pct.to_numpy()

    inputs = pd.read_csv(ml / "11_SCAPS_Benchmark" / "existing_SCAPS_benchmark" / "benchmark_inputs.csv")
    result = pd.read_csv(ml / "11_SCAPS_Benchmark" / "existing_SCAPS_benchmark" / "benchmark_outputs.csv").rename(columns={"PCE_SCAPS_pct": "PCE_pct"})
    assert (inputs.Simulation_ID == result.Simulation_ID).all()
    bench = pd.concat([inputs[["Simulation_ID", *X_names]], result[[*KEYS, "Valid"]]], axis=1)
    bench = bench[bench.Valid].drop(columns="Valid").assign(Dataset_Group="Benchmark", Variant="", Film_ID="")

    def ratios(q):
        """|error| / standard deviation for the four outputs and the rebuilt PCE."""
        P, S, Y = model.predict(q[X_names]), deviations(model, q[X_names]), q[KEYS].to_numpy(float)
        pce, s = rebuilt(P, S, correlation)
        return np.column_stack([np.abs(Y - P) / S, np.abs(Y[:, 3] - pce) / np.where(s > 0, s, np.inf)])

    calibration = ratios(data[data.Dataset_Group == "C"])
    n = len(calibration)
    factors = {f"{p:.2f}": np.quantile(calibration, np.ceil((n + 1) * p) / n, axis=0, method="higher").tolist() for p in LEVELS}
    groups = {"Benchmark": bench, "E": data[data.Dataset_Group == "E"]}
    groups |= {v: q for v, q in data[data.Dataset_Group == "D"].groupby("Variant")}
    coverage = {g: {"rows": len(q), **{p: (r <= np.array(f)).mean(0).round(4).tolist() for p, f in factors.items()}} for g, q in groups.items() for r in [ratios(q)]}
    noise = [float(e.model_.kernel_.k2.noise_level) for e in model.estimators_]
    (HERE / "models" / "uncertainty.json").write_text(json.dumps({
        "source_md5": hashlib.md5((ml / "03_Trained_Models" / "Gaussian_Process.joblib").read_bytes()).hexdigest(),
        "columns": KEYS + ["PCE_from_Voc_Jsc_FF_pct"], "noise": noise, "jitter": [float(e.model_.alpha) for e in model.estimators_],
        "error_correlation": correlation.tolist(), "correlation_rows": len(folds), "calibration": {"group": "C", "rows": n}, "factors": factors, "coverage": coverage,
        "rebuilt_cross_validation": {"MAE": float(np.abs(fold_rebuilt - truth).mean()), "RMSE": float(np.sqrt(np.mean((fold_rebuilt - truth) ** 2))),
                                     "R2": float(1 - np.sum((fold_rebuilt - truth) ** 2) / np.sum((truth - truth.mean()) ** 2))}}, indent=1), encoding="utf8")

    reference = pd.read_csv(HERE / "tests" / "reference_predictions.csv")
    pd.DataFrame(deviations(model, reference[X_names]), columns=KEYS).to_csv(HERE / "tests" / "reference_std.csv", index=False, float_format="%.17g", lineterminator="\n")
    return pd.concat([data[["Simulation_ID", "Dataset_Group", "Variant", "Film_ID", *X_names, *KEYS]], bench], ignore_index=True)


def importance(research):
    folder = research / "07_Multi_Output_ML_Integration" / "07_SHAP_Feature_Importance"
    parts = [pd.read_csv(folder / f).query("Model == 'Gaussian Process'").drop(columns="Model").assign(Measure=m) for f, m in
             (("permutation_share_percent.csv", "Permutation share (%)"), ("shap_mean_absolute.csv", "Mean absolute SHAP (V, mA/cm2, points)"))]
    pd.concat(parts).to_csv(HERE / "models" / "research_importance.csv", index=False, lineterminator="\n")


def compare_part(research, part, parts):
    """Every 'parts'-th simulation, starting with number 'part'."""
    sys.path.insert(0, str(HERE))
    from src.parameters import BY_KEY, GAP
    from src.scaps_export import absorption_text, model_text
    manifest = pd.read_csv(research / "01_Dataset_Information" / "simulation_manifest.csv", keep_default_na=False).iloc[part::parts]
    body = lambda text: text[text.index("convergence"):].replace("\r\n", "\n")
    for r in manifest.itertuples(index=False):
        x = {k: float(getattr(r, GAP if k == GAP else k)) for k in BY_KEY}
        name = Path(r.Absorption_File).name
        old, new = (research / r.SCAPS_Model).read_text(encoding="latin1"), model_text(x, name, "check")
        assert body(old) == body(new), r.Simulation_ID
        table, mine = (research / r.Absorption_File).read_text(encoding="latin1"), absorption_text(x[GAP])
        assert table.split("\n", 1)[1] == mine.split("\n", 1)[1], r.Simulation_ID
    return len(manifest)


def check_scaps_files(research, parts=4):
    """Rebuild every original .def and .abs file from the 12 inputs and compare them with the originals, in a few processes."""
    with ProcessPoolExecutor(parts) as pool:
        n = sum(pool.map(compare_part, [research] * parts, range(parts), [parts] * parts))
    print(f"identical to the originals: {n} .def files and {n} .abs tables (only comment lines differ)")


def main(research):
    ml = research / "07_Multi_Output_ML_Integration"
    sys.path[:0] = [str(HERE), str(ml / "02_Python_Scripts")]
    import joblib
    model = joblib.load(ml / "03_Trained_Models" / "Gaussian_Process.joblib")
    names = json.loads((ml / "03_Trained_Models" / "configurations.json").read_text(encoding="utf8"))["models"]["Gaussian Process"]["inputs"]
    for folder in ("assets/scaps", "data", "tests/scaps_fixtures"):
        (HERE / folder).mkdir(parents=True, exist_ok=True)
    table = uncertainty(research, model, names)
    from src.parameters import GAP, MODEL_GAP, band_gap
    table.insert(4, GAP, table[MODEL_GAP] + band_gap(table.Se_x))
    table.drop(columns=MODEL_GAP).to_csv(HERE / "data" / "scaps_results.csv", index=False, float_format="%.12g", lineterminator="\n")
    importance(research)
    shutil.copyfile(research / "03_SCAPS_Models" / "Template" / "CdSeTe_template.def", HERE / "assets" / "scaps" / "CdSeTe_template.def")
    scaps = re.search(r'SCAPS_INSTALL", r"(.+?)"', (research / "02_Python_Scripts" / "config.py").read_text(encoding="utf8"))[1]
    shutil.copyfile(Path(scaps) / "absorption" / "CdTe.abs", HERE / "assets" / "scaps" / "CdTe.abs")
    manifest = pd.read_csv(research / "01_Dataset_Information" / "simulation_manifest.csv", keep_default_na=False).set_index("Simulation_ID")
    for i in FIXTURES:
        for column in ("SCAPS_Model", "Absorption_File"):
            path = research / manifest.loc[i, column]
            shutil.copyfile(path, HERE / "tests" / "scaps_fixtures" / path.name)
    keep = ["Se_x", "Eg_eV", "Thickness_um", "Lifetime_ns", "NA_cm3", "Mu_p_cm2Vs", "Mu_ratio", "CBO_eV", "S_interface_cms", "Back_barrier_eV", "T_front", "Rs_ohmcm2",
            "Chi_absorber_eV", "Chi_ZnO_eV", "Permittivity", "Mu_n_cm2Vs", "Et_eV", "Nt_bulk_cm3", "Nt_interface_cm2", "Back_workfunction_eV", "Absorption_File"]
    manifest.loc[list(FIXTURES), keep].to_csv(HERE / "tests" / "scaps_fixtures" / "inputs.csv", float_format="%.17g", lineterminator="\n")
    print(json.dumps(json.loads((HERE / "models" / "uncertainty.json").read_text(encoding="utf8"))["rebuilt_cross_validation"]))
    check_scaps_files(research)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    check_scaps_files(folder) if "--check" in sys.argv else main(folder)
