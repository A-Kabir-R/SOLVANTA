"""SCAPS model files for one configuration: the .def file, its .abs table and everything needed to check and use them.

Port of 02_Python_Scripts/2_generate_models.py, which wrote the 3,395 models behind the training data. tools/export_research_data.py rebuilds all of
them with this file and compares them line by line. SCAPS itself is never started here.
"""
import hashlib
import io
import json
import re
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .parameters import BY_KEY, DIRECT, GAP, OUTPUTS, PARAMETERS, REBUILT
from .physics import DERIVED, RSH, derive

FOLDER = Path(__file__).resolve().parent.parent / "assets" / "scaps"
TEMPLATE, REFERENCE = FOLDER / "CdSeTe_template.def", FOLDER / "CdTe.abs"
SCAPS_VERSION = "SCAPS 3.3.09"
SPECTRUM = "AM1.5G ed2 1 sun.spe"
URBACH_TAIL, HC = 0.012, 1239.84        # eV, eV·nm; assumed in the research project
STATUS = (("Generated", True), ("Structurally checked", True), ("Loaded in SCAPS", False), ("Simulated in SCAPS", False), ("Experimentally validated", False))


class ExportError(ValueError):
    """The model files cannot be written for this configuration."""


def available():
    return TEMPLATE.exists() and REFERENCE.exists()


@cache
def _template():
    return TEMPLATE.read_text(encoding="latin1")


@cache
def _reference():
    """CdTe absorption of S. Adachi as delivered with SCAPS: photon energy (eV) and absorption (1/m)."""
    rows = []
    for line in REFERENCE.read_text(encoding="latin1").splitlines():
        try:
            rows.append([float(v) for v in line.split()[:2]])
        except ValueError:
            continue
    table = np.array([r for r in rows if len(r) == 2])
    energy = HC / table[:, 0]
    order = np.argsort(energy)
    return energy[order], table[order, 1]


def absorption_text(gap):
    """The CdTe curve (gap 1.50 eV) moved to the band gap of the configuration, with a 12 meV exponential tail."""
    E0, A0 = _reference()
    e = np.r_[np.linspace(1.03, gap - .06, 30), np.linspace(gap - .058, gap + .10, 120), np.linspace(gap + .105, 4.13, 150)]
    edge = gap + .02
    at_edge = np.interp(edge - (gap - 1.50), E0, A0)
    y = np.maximum(np.where(e < edge, at_edge * np.exp((e - edge) / URBACH_TAIL), np.interp(e - (gap - 1.50), E0, A0)), 1)
    return f"/ CdSeTe, Eg={gap:.6f} eV: CdTe.abs shifted, 12 meV tail (nm, 1/m)\n" + "\n".join(f"{HC / a:.4f}\t{b:.5e}" for a, b in zip(e[::-1], y[::-1])) + "\n"


def _replace(text, pattern, value, times=1):
    new, n = re.subn(pattern, lambda m: m.group(1) + value, text, flags=re.M)
    if n != times:
        raise ExportError(f"The SCAPS template does not have the expected line: {pattern}")
    return new


def _layer_value(text, name, value):
    """A layer line holds seven numbers and two flags. Numbers 1, 2, 3, 6 and 7 carry the value."""
    s = f"{value:.6f}" if name in ("chi", "Eg", "eps") else f"{value:.6e}"
    new, n = re.subn(rf"^({re.escape(name)} :)(.*)$", lambda m: m.group(1) + "\t " + "\t ".join([s, s, s] + m.group(2).split("\t")[4:6] + [s, s] + m.group(2).split("\t")[8:]),
                     text, flags=re.M)
    if n != 1:
        raise ExportError(f"The SCAPS template does not have the expected layer line: {name}")
    return new


def model_text(x, absorption_file, label):
    """x: {input: value in training units}. All lengths, densities and mobilities are converted to the SI units of a .def file."""
    d = derive(pd.DataFrame([x])).iloc[0]
    parts = re.split(r"(?m)^(?=(?:back contact|layer|front contact)\s*$)", _template())
    if len(parts) != 6:
        raise ExportError("The SCAPS template does not have two contacts and three layers.")
    head, back, absorber, buffer, window, front = parts
    note = (f"> {label}\n> Written by SOLVANTA in the syntax of the template above. Not saved, loaded or run by SCAPS.\n"
            f"> First copy {absorption_file} into the folder 'absorption' of SCAPS. Without it SCAPS continues with another absorption.\n")
    head = re.sub(r"(?s)> Externally authored.*?(?=\nconvergence)", lambda m: note, head)
    back = _replace(back, r"^(Fi_m : ).*$", f"{d.Back_workfunction_eV:10.6f} [eV]")
    a = _replace(absorber, r"^(name : ).*$", "CdSeTe absorber")
    a = _replace(a, r"^(d : ).*$", f"{x['Thickness_um'] * 1e-6:.6e} [m]")
    for name, value in (("eps", d.Permittivity), ("chi", d.Chi_absorber_eV), ("Eg", x[GAP]), ("mu_n", d.Mu_n_cm2Vs * 1e-4), ("mu_p", x["Mu_p_cm2Vs"] * 1e-4),
                        ("Na(y)", x["NA_cm3"] * 1e6), ("Nt(x)", d.Nt_bulk_cm3 * 1e6)):
        a = _layer_value(a, name, value)
    a = _replace(a, r"^(N(?:left|right) : ).*$", f"{d.Nt_bulk_cm3 * 1e6:.6e} [/m^3]", 2)
    a = _replace(a, r"^(absorptionfile pure A material \(y=0\) : ).*$", absorption_file)
    a = _replace(a, r"^(Et : ).*$", f"{d.Et_eV:.6f} [eV]", 2)           # bulk and interface defect
    a = _replace(a, r"^(N : ).*$", f"{d.Nt_interface_cm2 * 1e4:.6e} [/m^2]")
    b = _layer_value(buffer, "chi", d.Chi_ZnO_eV)
    f = _replace(front, r"^(filter value: ).*$", f"{x['T_front']:.8e}")
    f = _replace(f, r"^(Rs \[Ohm\.m2\] : ).*$", f"{x['Rs_ohmcm2'] * 1e-4:.6e}")
    f = _replace(f, r"^(Gsh \[S/m2\] : ).*$", f"{1e4 / RSH:.6e}")
    return "".join((head, back, a, b, window, f))


# --- reading a model back -----------------------------------------------------------------------------------------------------------------------------

def read_model(text):
    """The physical inputs of a .def file in the units of SOLVANTA, read from the text alone."""
    parts = re.split(r"(?m)^(?=(?:back contact|layer|front contact)\s*$)", text)
    if len(parts) != 6:
        raise ExportError("The file does not have two contacts and three layers.")
    _, back, absorber, buffer, window, front = parts

    def one(part, name, which=0):
        found = re.findall(rf"^{re.escape(name)}\s*(.*)$", part, flags=re.M)
        if len(found) <= which:
            raise ExportError(f"The line '{name}' is missing.")
        return found[which].strip()

    value = lambda part, name, which=0: float(one(part, name, which).split()[0])
    same = [value(absorber, n) for n in ("Nt(x) :", "Nleft :", "Nright :")]
    if max(same) != min(same):
        raise ExportError("The three bulk defect densities differ.")
    chi, gap, doping, work = value(absorber, "chi :"), value(absorber, "Eg :"), value(absorber, "Na(y) :") / 1e6, value(back, "Fi_m :")
    from .physics import KT, NV, SIGMA_BULK, SIGMA_INTERFACE, VTH
    return {"layers": [one(p, "name :") for p in (absorber, buffer, window)], "absorption_file": one(absorber, "absorptionfile pure A material (y=0) :"),
            GAP: gap, "Thickness_um": value(absorber, "d :") * 1e6, "Lifetime_ns": 1e9 / (SIGMA_BULK * VTH * same[0] / 1e6), "NA_cm3": doping,
            "Mu_p_cm2Vs": value(absorber, "mu_p :") * 1e4, "Mu_ratio": value(absorber, "mu_n :") / value(absorber, "mu_p :"), "CBO_eV": chi - value(buffer, "chi :"),
            "S_interface_cms": value(absorber, "N :") / 1e4 * SIGMA_INTERFACE * VTH, "Back_barrier_eV": chi + gap - KT * np.log(NV / doping) - work,
            "T_front": value(front, "filter value:"), "Rs_ohmcm2": value(front, "Rs [Ohm.m2] :") * 1e4, "Chi_absorber_eV": chi, "Permittivity": value(absorber, "eps :"),
            "Rsh_ohmcm2": 1e4 / value(front, "Gsh [S/m2] :")}


def check(x, text, absorption, absorption_file):
    """Structural checks: [(what, passed)]. The physical inputs are read back from the finished text and compared with the configuration."""
    back, d = read_model(text), derive(pd.DataFrame([x])).iloc[0]
    close = lambda a, b, absolute=2e-6: abs(a - b) <= absolute + 2e-6 * abs(b)
    curve = np.array([[float(v) for v in line.split()] for line in absorption.splitlines()[1:]])
    names = {p.key: p.name for p in PARAMETERS}
    results = [("Layers in the order of the template: absorber, ZnO buffer, FTO window", back["layers"] == ["CdSeTe absorber", "i-ZnO buffer", "n-FTO window"]),
               ("The .def file names the .abs file of this package", back["absorption_file"] == absorption_file),
               ("The .abs table has 300 rising wavelengths and positive absorption", curve.shape == (300, 2) and (np.diff(curve[:, 0]) > 0).all() and (curve[:, 1] > 0).all()),
               ("The absorption edge belongs to this band gap", close(float(re.search(r"Eg=([\d.]+)", absorption)[1]), x[GAP])),
               ("Every other line is the same as in the template", _same_skeleton(text)),
               ("Electron affinity, permittivity and shunt resistance follow the research equations", close(back["Chi_absorber_eV"], d.Chi_absorber_eV)
                and close(back["Permittivity"], d.Permittivity) and close(back["Rsh_ohmcm2"], RSH))]
    return results + [(f"{names[k]} read back from the .def file", close(back[k], x[k])) for k in names if k != "Se_x"]


def _same_skeleton(text):
    """The file has the lines of the template with other numbers: same number of lines, same words before each colon."""
    words = lambda t: [re.split(r":", line)[0].strip() for line in t[t.index("convergence"):].splitlines()]
    return words(text) == words(_template())


# --- package ------------------------------------------------------------------------------------------------------------------------------------------

SCRIPT = ("clear all", "clear actions", "load definitionfile {name}.def", "action workingpoint.temperature 300", "action light", f"action spectrumfile {SPECTRUM}",
          "action iv.doiv", "action iv.startV 0.0", "action iv.stopV 1.3", "action iv.increment 0.02", "action iv.stopafterVoc", "calculate singleshot", "save results.iv {name}.iv")
# The folders have the names of the SCAPS folders, so they can be copied into the installation as they are.
README = """SCAPS package written by SOLVANTA
Candidate {id}: {name}
Origin: {origin}

STATUS
{status}
This package was not loaded or run in SCAPS. Another package of the same form was: SCAPS 3.3.09, 2 January 2027, all values arrived correctly.
The values in predictions.csv come from a machine-learning model, not from SCAPS.
Prediction domain: {domain}

FILES
def/{file}.def               cell model in the syntax of {version}
absorption/{file}.abs        absorption of the CdSeTe layer (wavelength in nm, absorption in 1/m)
script/{file}.script         the same commands that ran the training simulations (optional)
inputs.csv                   the 12 inputs and the quantities derived from them
predictions.csv              predicted Voc, Jsc, FF and PCE, with intervals
manifest.json                the same information for programs, with checksums

HOW TO RUN THIS CONFIGURATION IN SCAPS
1. Extract the package. Do not rename the files: the .def file finds the .abs file by its name.
2. Copy the folders def, absorption and script of this package into your SCAPS folder, where folders with the same names exist.
   Windows may ask for permission. Nothing of SCAPS is replaced.
3. Start SCAPS, choose 'Set problem', then 'load', and open {file}.def from the folder def of SCAPS.
4. Compare the layer values with inputs.csv. Temperature 300 K, illumination on, spectrum '{spectrum}'.
5. Calculate the I-V curve from 0 V in steps of 0.02 V until Voc. Or run {file}.script, which does steps 3 to 5.
6. Compare Voc, Jsc, FF and eta with predictions.csv. Typical differences inside the trained ranges: 0.013 V, 0.39 mA/cm2, 1.3 points, 0.23 points.

IMPORTANT: THE .abs FILE HAS TO BE IN THE SCAPS FOLDER FIRST
SCAPS looks for it only in its own folder 'absorption', not next to the .def file. If it is missing, SCAPS reports
"absorption file ... not found; absorption set to internal SCAPS model" and CONTINUES with another absorption.
The results then look normal but belong to another cell. Copy the file, load the .def file again and calculate again.

WHAT THE MODEL ASSUMES
- Back contact / p-CdSeTe / 50 nm ZnO / 500 nm FTO. Light enters through the FTO. Shunt resistance 2,000 Ohm.cm2.
- The front transmission of inputs.csv is the 'filter value' of the front contact. Do not add a second filter or reduce the spectrum again.
- Absorption: the CdTe table of S. Adachi that SCAPS delivers, moved from 1.50 eV to the band gap of this configuration, with an assumed 12 meV tail.
  It is not a measured spectrum of the films.
- Lifetime and recombination velocity are entered as defect densities, with the equations listed in inputs.csv.
- ZnO donor density in the template: 1e11 cm-3.
"""


def files(config, result):
    """{path: bytes} for one evaluated configuration (src/configuration.py). Raises ExportError if the files would not represent it."""
    x, name = dict(config.inputs), config.file_name
    if not available():
        raise ExportError("The SCAPS template or the reference absorption table is missing, so only the parameters can be exported.")
    problems = result.export_problems
    if problems:
        raise ExportError(" ".join(problems))
    absorption = absorption_text(x[GAP])
    text = model_text(x, f"{name}.abs", f"{config.id}: {config.name}".encode("latin1", "replace").decode("latin1"))
    checks = check(x, text, absorption, f"{name}.abs")
    if not all(ok for _, ok in checks):
        raise ExportError("Structural check failed: " + "; ".join(t for t, ok in checks if not ok))
    windows = lambda t: t.replace("\r\n", "\n").replace("\n", "\r\n").encode("latin1")
    out = {f"def/{name}.def": windows(text), f"absorption/{name}.abs": windows(absorption),
           f"script/{name}.script": windows("\n".join(SCRIPT).format(name=name) + "\n"), **parameter_files(config, result)}
    manifest = {**result.facts(), "scaps": {"target_version": SCAPS_VERSION, "template": TEMPLATE.name, "template_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
                "reference_absorption": "CdTe, S. Adachi, as delivered with SCAPS", "reference_sha256": hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
                "definition_file": f"{name}.def", "absorption_file": f"{name}.abs", "spectrum": SPECTRUM, "temperature_K": 300},
                "verification": {"status": {k: done for k, done in STATUS}, "structural_checks": {t: bool(ok) for t, ok in checks}},
                "sha256": {p: hashlib.sha256(b).hexdigest() for p, b in out.items()}}
    out["manifest.json"] = json.dumps(manifest, indent=1, ensure_ascii=False).encode("utf8")
    out["README_SCAPS.txt"] = windows(README.format(id=config.id, name=config.name.replace("²", "2"), origin=config.origin, file=name, version=SCAPS_VERSION, spectrum=SPECTRUM, domain=result.domain_text,
                                                    status="\n".join(f"[{'x' if done else ' '}] {k}" for k, done in STATUS)).encode("ascii", "replace").decode())
    return out


def parameter_files(config, result):
    """The tables that do not depend on the SCAPS template."""
    x, d = config.inputs, result.derived
    rows = [(p.key, p.name, repr(x[p.key]), p.unit, "input") for p in PARAMETERS]
    rows += [(k, DERIVED[k][0], repr(float(d[k])), DERIVED[k][1], "= " + DERIVED[k][2]) for k in DERIVED]
    table = lambda rows, head: pd.DataFrame(rows, columns=head).to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
    predictions = []
    for o in (*OUTPUTS[:3], None, OUTPUTS[3]):
        key = REBUILT if o is None else o.key
        s, lo, hi = result.interval(key)
        predictions.append((key, "rebuilt from Voc x Jsc x FF, used for ranking" if o is None else "predicted directly, for comparison" if key == DIRECT else "predicted", result.outputs[key], "%" if o is None else o.unit, s, lo, hi))
    return {"inputs.csv": table(rows, ["Column", "Quantity", "Value", "Unit", "Source"]),
            "predictions.csv": table(predictions, ["Column", "Kind", "Value", "Unit", "Standard_deviation", "Lower_90", "Upper_90"])}


def zip_bytes(contents):
    """Reproducible archive: the same contents always give the same bytes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path, data in contents.items():
            z.writestr(zipfile.ZipInfo(path, (2027, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def package(pairs):
    """pairs: [(configuration, result)]. One configuration: one folder. Several: one folder each and a table of all of them.
    Returns (bytes, [(configuration, reason)] for configurations without model files)."""
    contents, rows, left_out = {}, [], []
    for config, result in pairs:
        folder = f"candidate_{config.id}"
        if any(p.startswith(folder + "/") for p in contents):
            continue                                        # the same configuration was added twice
        try:
            part, kind = files(config, result), "SCAPS model"
        except ExportError as problem:
            left_out.append((config, str(problem)))
            part, kind = {**parameter_files(config, result), "NO_SCAPS_MODEL.txt": f"Only the parameters are exported. {problem}\n".encode()}, "parameters only"
        contents |= {f"{folder}/{p}": b for p, b in part.items()}
        rows.append({"Folder": folder, "Name": config.name, "Origin": config.origin, "Contents": kind, "Domain": result.domain_text,
                     **{k: config.inputs[k] for k in BY_KEY}, **{f"Predicted_{k}": v for k, v in result.outputs.items()}})
    if len(rows) > 1:
        contents["manifest.csv"] = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
    return zip_bytes(contents), left_out
