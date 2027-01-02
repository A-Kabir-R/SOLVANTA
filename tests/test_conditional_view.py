"""The section on the dependence of one input on a second one, in the real application."""
import re

import pytest
from conftest import settings
from views import opened, widget

from src import analysis
from src.parameters import BY_KEY, DIRECT, GAP, PARAMETERS, REBUILT
from src.pipeline import run_optimisation

VOC = "Voc_V"


@pytest.fixture(scope="module")
def study(model):
    return run_optimisation(settings(count=600, seed=2027), model)


def section(run):
    a = opened(run)
    widget(a.button_group, f"section_{run.id}").set_value("Influence").run()
    widget(a.button_group, f"influence_view_{run.id}").set_value("Direction (SHAP)").run()
    assert not a.exception, [e.message for e in a.exception]
    return a


def page(a):
    return " ".join(m.value for m in a.markdown) + " ".join(c.value for c in a.caption)


def test_the_section_shows_predictions_first_and_keeps_the_choice(study):
    a, s = section(study), study.id
    assert widget(a.button_group, f"dependence_view_{s}").value == "Physical Response — Recommended" and "Method: partial dependence" in page(a) and "A SHAP value is" not in page(a)
    widget(a.selectbox, f"dependence_input_{s}").set_value("Mu_p_cm2Vs").run()
    widget(a.selectbox, f"dependence_second_{s}").set_value("Lifetime_ns").run()
    widget(a.button_group, f"dependence_output_{REBUILT}_{s}").set_value("Voc").run()
    e = analysis.effects(analysis.conditional(study, "Mu_p_cm2Vs", "Lifetime_ns")[1], VOC, True)
    shown = re.search(r"predicted Voc by ([+−]\d+) mV at a carrier lifetime of .*?, ([+−]\d+) mV .*? and ([+−]\d+) mV", page(a)).groups()
    assert [int(v.replace("−", "-")) for v in shown] == [round(1000 * v) for v in e.table.Change]
    widget(a.button_group, f"dependence_view_{s}").set_value("SHAP Dependence — Advanced").run()
    assert not a.exception and "How does the contribution depend on the value of one input?" in page(a) and "It is not a predicted Voc" in page(a) and "averaged in groups" in page(a)
    boxes = {b.label: b.value for b in a.selectbox}
    assert boxes["Input"] == "Mu_p_cm2Vs" and boxes["Colour by"] == "Lifetime_ns"


def test_a_point_can_still_be_inspected(study):
    a, s = section(study), study.id
    a.session_state[f"conditional_point_{widget(a.selectbox, f'dependence_input_{s}').value}_{s}"] = True
    a.run()
    assert not a.exception and "it is not one cell" in page(a) and any("SCAPS" in b.label for b in [*a.button, *a.get("download_button")])


FILM = {"Se_x": (0.2, 0.2, "fraction"), GAP: (1.4164, 1.4164, "eV"), "Thickness_um": (0.298, 0.298, "µm")}
LONG = {"extrapolate": True, "Lifetime_ns": (20.0, 200.0, "ns"), "Thickness_um": (200.0, 3000.0, "nm")}


@pytest.mark.parametrize("changes", [FILM, {"objectives": (DIRECT,)}, LONG], ids=["film", "direct PCE", "exploratory"])
def test_the_section_follows_the_study(model, changes):
    run = run_optimisation(settings(count=600, **changes), model)
    a = section(run)
    offered = [o for b in a.selectbox for o in b.options]
    assert "In this study" in page(a) and not any(BY_KEY[k].name in offered for k in BY_KEY if k not in run.settings.variable)
    assert ("predicted directly, as you selected" in page(a)) == (run.settings.efficiency == DIRECT)


def test_one_variable_input_has_one_curve(model):
    one = {p.key: (p.low, p.low, p.unit) for p in PARAMETERS} | {"Se_x": (0.2, 0.2, "fraction"), GAP: (1.41, 1.41, "eV"), "Lifetime_ns": (1.0, 10.0, "ns"), "Mu_p_cm2Vs": (10.0, 10.0, "cm²/V·s")}
    a = section(run_optimisation(settings(count=300, **one), model))
    assert "Increasing carrier lifetime from 1 to 10 ns" in page(a) and "interaction" not in page(a)
