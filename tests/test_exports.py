import io

import numpy as np
import pandas as pd
import pytest
from conftest import ALL, settings
from pypdf import PdfReader

from src import exporting
from src.formatting import number, output, with_unit
from src.parameters import DIRECT, OUTPUT_BY_KEY, OUTPUTS, PARAMETERS, REBUILT, TARGETS
from src.pipeline import run_optimisation


def read(data):
    return pd.read_csv(io.BytesIO(data), comment="#"), data.decode("utf-8-sig")


def test_all_predictions_file(run, model):
    table, text = read(exporting.all_csv(run))
    assert len(table) == 2_000 and {p.key for p in PARAMETERS} <= set(table)
    assert np.allclose(table["Absorber thickness [nm]"], table.Thickness_um * 1000) and np.allclose(table["Selenium content [%]"], table.Se_x * 100)
    assert np.allclose(table["Acceptor doping [m⁻³]"], table.NA_cm3 * 1e6) and "Series resistance [Ω·cm²]" not in table
    assert table.Eg_eV.between(1.34, 1.51).all() and "Range of Eg_eV: 1.34 to 1.51 eV" in text and "dEg" not in text and "shift" not in text.lower()
    again = model.predict(table)                        # the file alone is enough to repeat the predictions
    for o in OUTPUTS:
        assert np.allclose(table[f"Predicted_{o.key}"], run.outputs[o.key], rtol=1e-6) and np.allclose(again[o.key], table[f"Predicted_{o.key}"], atol=1e-4)
    for piece in ("Candidates requested: 2,000", "Random seed: 7", "Scrambled Sobol", "maximise Voc, maximise Jsc, maximise FF, maximise PCE",
                  "Prediction time:", "Range of Thickness_um: 200 to 3000 nm", "Not measurements"):
        assert piece in text


def test_best_file_agrees_with_the_screen(run):
    table, _ = read(exporting.best_csv(run))
    screen = exporting.comparison(run).set_index("Quantity")
    assert table.Result.tolist() == list(screen.columns[1:])
    for i, title in enumerate(table.Result):
        assert screen.loc["Direct PCE, for comparison", title] == output(table[f"Predicted_{DIRECT}"][i], OUTPUT_BY_KEY[DIRECT])
        for o in TARGETS:
            assert screen.loc[f"Predicted {o.symbol}", title] == output(table[f"Predicted_{o.key}"][i], o)
        assert screen.loc["Absorber thickness", title] == number(table["Absorber thickness [nm]"][i])
        assert table.Candidate_number[i] - 1 == dict(run.recommended())[title]


def test_pdf_agrees_with_the_run(run):
    pages = PdfReader(io.BytesIO(exporting.pdf_report(run))).pages
    text = " ".join(" ".join(p.extract_text() for p in pages).split())
    best = run.outputs[REBUILT][run.eligible].max()
    for piece in ("SOLVANTA", f"{best:.2f}", "2,000", "Scrambled Sobol", "200 nm", "3,000 nm", "Not measurements", "PCE is rebuilt from the predicted Voc × Jsc × FF", "Direct PCE", "90% interval", "Why these configurations", "In domain", "Trained range", "Band gap", "1.51 eV"):
        assert piece in text, piece
    assert "dEg" not in text and "shift" not in text.lower()


def test_reports_for_other_kinds_of_runs(model):
    for s in (settings(count=1_000, objectives=(DIRECT,)), settings(count=1_000, NA_cm3=(5e16, 1e17, "cm⁻³")), settings(count=1_000, objectives=ALL[:2], extrapolate=True, Lifetime_ns=(1.0, 200.0, "ns"))):
        r = run_optimisation(s, model)
        assert exporting.pdf_report(r).startswith(b"%PDF") and len(read(exporting.all_csv(r))[0]) == 1_000 and all(exporting.verdict(r))
        assert ("Extrapolation risk" in " ".join(exporting.caveats(r))) == bool(s.warnings())


def test_pce_check_is_reported(run):
    table, _ = read(exporting.all_csv(run))
    assert np.allclose(table[f"Predicted_{REBUILT}"], table.Predicted_Voc_V * table.Predicted_Jsc_mAcm2 * table.Predicted_FF_pct / 100, rtol=1e-6)


@pytest.mark.parametrize("value, text", [(0, "0"), (0.18, "0.18"), (3300, "3,300"), (1e14, "10¹⁴"), (2.93e15, "2.93 × 10¹⁵"), (-0.06, "−0.06"), (3e-11, "3 × 10⁻¹¹"), (99999.9, "100,000"), (1e5, "10⁵"), (21.7093, "21.71")])
def test_numbers_as_text(value, text):
    assert number(value) == text


def test_units_as_text():
    assert with_unit(24, "%") == "24%" and with_unit(0.24, "fraction") == "0.24" and with_unit(180, "nm") == "180 nm"
