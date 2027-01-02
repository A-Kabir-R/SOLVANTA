"""Configurations and their SCAPS packages. Nothing here starts SCAPS: the files are compared with original SCAPS files of the research project."""
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader

from src import configuration as c
from src import exporting, films, scaps_export
from src.parameters import BY_KEY, DIRECT, GAP, PARAMETERS, REBUILT, TARGETS
from src.physics import DERIVED, derive
from src.validation import EXPLORATORY, UNSUPPORTED

FIXTURES = Path(__file__).parent / "scaps_fixtures"
ORIGINAL = pd.read_csv(FIXTURES / "inputs.csv", keep_default_na=False)
NAMES = ORIGINAL.Simulation_ID.tolist()


def cell(row=0, **changes):
    return c.Configuration({p.key: float(ORIGINAL[p.key][row]) for p in PARAMETERS} | changes, f"cell {row}")


def unzip(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    assert z.testzip() is None
    return {n: z.read(n) for n in z.namelist()}


def body(text):
    """Everything below the comment lines, which hold names and dates."""
    return text[text.index("convergence"):].splitlines()


@pytest.mark.parametrize("i, name", list(enumerate(NAMES)))
def test_files_equal_the_original_scaps_models(i, name):
    x = ORIGINAL.iloc[i]
    ours = scaps_export.model_text({p.key: float(x[p.key]) for p in PARAMETERS}, f"abs_{name}.abs", name)
    assert body(ours) == body((FIXTURES / f"{name}.def").read_bytes().decode("latin1").replace("\r\n", "\n"))
    strip = lambda t: [line for line in t.splitlines() if line.strip() and not line.startswith(">")]
    assert strip(scaps_export.absorption_text(float(x[GAP]))) == strip((FIXTURES / f"abs_{name}.abs").read_bytes().decode("latin1").replace("\r\n", "\n"))


def test_derived_quantities_equal_the_original_ones():
    d = derive(ORIGINAL)
    for k in DERIVED:
        assert np.allclose(d[k], ORIGINAL[k], rtol=1e-9), k


def test_values_survive_the_round_trip():
    for i in range(len(ORIGINAL)):
        x = cell(i).inputs
        back = scaps_export.read_model(scaps_export.model_text(x, "a.abs", "test"))
        for k in ("Thickness_um", "Lifetime_ns", "NA_cm3", "Mu_p_cm2Vs", "Mu_ratio", "CBO_eV", "S_interface_cms", "T_front", "Rs_ohmcm2", GAP):
            assert back[k] == pytest.approx(x[k], rel=2e-5, abs=2e-6), k


def test_package_is_complete_and_consistent(model):
    config = cell(1)
    result = c.evaluate(config, model)
    data, left_out = scaps_export.package([(config, result)])
    f, folder, name = unzip(data), f"candidate_{config.id}", config.file_name
    assert not left_out and set(f) == {f"{folder}/{p}" for p in (f"def/{name}.def", f"absorption/{name}.abs", f"script/{name}.script", "inputs.csv", "predictions.csv", "manifest.json", "README_SCAPS.txt")}
    m = json.loads(f[f"{folder}/manifest.json"])
    for path, digest in m["sha256"].items():
        assert hashlib.sha256(f[f"{folder}/{path}"]).hexdigest() == digest
    device = f[f"{folder}/def/{name}.def"].decode("latin1")
    assert re.findall(r"[^\\/\s]+\.abs", device[device.index("convergence"):]) == [f"{name}.abs"]                  # the only absorption file it needs is in the package
    assert m["verification"]["status"] == {"Generated": True, "Structurally checked": True, "Loaded in SCAPS": False, "Simulated in SCAPS": False, "Experimentally validated": False}
    assert all(m["verification"]["structural_checks"].values()) and m["prediction_domain"]["class"] == "In domain" and m["model"]["source_md5"] == model.source_md5
    values = pd.read_csv(io.BytesIO(f[f"{folder}/inputs.csv"])).set_index("Column").Value
    assert all(float(values[p.key]) == config.inputs[p.key] == m["inputs"][p.key]["value"] for p in PARAMETERS)          # full precision everywhere
    predicted = pd.read_csv(io.BytesIO(f[f"{folder}/predictions.csv"])).set_index("Column").Value
    assert predicted[REBUILT] == pytest.approx(result.outputs[REBUILT]) and predicted[DIRECT] == pytest.approx(result.outputs[DIRECT])
    readme = f[f"{folder}/README_SCAPS.txt"].decode()
    assert "absorption set to internal SCAPS model" in readme and {n.split("/")[1] for n in f if n.count("/") == 2} == {"def", "absorption", "script"}      # folder names of SCAPS
    everything = b"\n".join(f.values()).decode("latin1")
    assert not re.search(r"[A-Z]:[\\/]|Users|/home/", everything)                                                          # no path of a developer's computer
    assert scaps_export.package([(config, result)])[0] == data                                                            # the same cell, the same bytes


def test_several_configurations_do_not_collide(model):
    configs = [cell(0), cell(1), cell(1), cell(2, Lifetime_ns=100.0)]
    data, left_out = scaps_export.package([(q, c.evaluate(q, model)) for q in configs])
    f = unzip(data)
    table = pd.read_csv(io.BytesIO(f["manifest.csv"]))
    assert not left_out and len(table) == 3 == len({n.split("/")[0] for n in f if "/" in n}) and len([n for n in f if n.endswith(".def")]) == 3
    assert table.Domain.tolist()[2].startswith("Extrapolation")


def test_impossible_models_are_exported_as_parameters_only(model):
    config = cell(0, **{GAP: 1.1, "Se_x": 0.2})
    result = c.evaluate(config, model)
    assert result.domain == UNSUPPORTED and result.export_problems
    data, left_out = scaps_export.package([(config, result)])
    f = unzip(data)
    assert len(left_out) == 1 and not any(n.endswith((".def", ".abs")) for n in f) and any("NO_SCAPS_MODEL" in n for n in f)
    with pytest.raises(scaps_export.ExportError):
        scaps_export.files(config, result)


def test_missing_template(model, monkeypatch, tmp_path):
    monkeypatch.setattr(scaps_export, "TEMPLATE", tmp_path / "none.def")
    config = cell(0)
    assert not scaps_export.available() and len(scaps_export.package([(config, c.evaluate(config, model))])[1]) == 1


def test_configuration_identity():
    a, b = cell(0), cell(0)
    assert a == b and a.id == b.id == a.renamed("another name").id and a.id != cell(0, Lifetime_ns=0.3000001).id and a.file_name.endswith(a.id)


def test_evaluation_matches_the_model_and_marks_the_domain(model):
    config = cell(1)
    r = c.evaluate(config, model)
    Y = model.predict(config.table()).iloc[0]
    assert r.outputs == Y.to_dict() and r.consistency == pytest.approx(abs(Y[DIRECT] - Y[REBUILT])) and r.plausible and not r.reasons
    assert all(r.interval(o.key)[1] <= r.outputs[o.key] <= r.interval(o.key)[2] for o in TARGETS) and r.distance == pytest.approx(0, abs=1e-6)      # B0001 is a training cell
    beyond = c.evaluate(cell(1, Lifetime_ns=100.0), model)
    assert beyond.domain == EXPLORATORY and "Carrier lifetime" in beyond.reasons[0] and not beyond.export_problems and beyond.distance > 0


def test_candidate_of_a_study_keeps_its_exact_inputs(run, model):
    row = run.optimum.balanced
    config = c.from_candidate(run, row)
    assert config.inputs == run.inputs.iloc[row].to_dict() and config.study == run.id and config.candidate == row + 1
    assert c.evaluate(config, model).outputs[REBUILT] == pytest.approx(run.outputs[REBUILT].iloc[row], rel=1e-9)


def test_single_prediction_files(model):
    config = c.Configuration(films.preset(films.FILMS[1], films.scaps_condition(films.FILMS[1])).iloc[0].to_dict(), "Film C-104")
    r = c.evaluate(config, model)
    text = c.single_csv(r).decode("utf-8-sig")
    assert config.id in text and "Predicted" not in text.splitlines()[0] and repr(r.outputs[REBUILT]) in text and "not a measurement" in text
    page = " ".join(" ".join(p.extract_text() for p in PdfReader(io.BytesIO(exporting.single_pdf(r, {k: p.unit for k, p in BY_KEY.items()}))).pages).split())
    for piece in ("Film C-104", f"{r.outputs[REBUILT]:.2f}", "0.39 µm", "Electron affinity", "In domain", "Not measurements"):
        assert piece in page, piece
    assert json.loads(c.facts_json(r))["candidate_id"] == config.id
