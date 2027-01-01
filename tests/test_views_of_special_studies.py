"""Studies with fixed inputs, with one variable input and without any recommendation."""
import pytest
from conftest import settings
from views import SECTIONS, opened, widget, words

from src import analysis
from src.parameters import GAP, PARAMETERS
from src.pipeline import run_optimisation


def test_only_the_open_section_is_calculated(model):
    run = run_optimisation(settings(count=1_000, seed=11), model)
    opened(run)
    assert not any(k[0] in ("family", "surface") for k in run.cache if isinstance(k, tuple))


def test_sections_show_the_ranges_of_the_study(model):
    """Fixed inputs are never offered as an axis, and the analyses start from the ranges that were entered."""
    run = run_optimisation(settings(count=1_000, Thickness_um=(0.5, 0.5, "µm"), Lifetime_ns=(1.0, 10.0, "ns")), model)
    a = opened(run)
    widget(a.button_group, f"section_{run.id}").set_value("Response").run()
    assert not a.exception and "fixed: absorber thickness" in words(a)
    offered = [o for box in a.selectbox for o in box.options]
    assert "Carrier lifetime" in offered and "Absorber thickness" not in offered
    assert analysis.response(run, "Lifetime_ns").x[[0, -1]] == pytest.approx([1, 10])


def test_a_study_without_recommendation_says_so(model):
    run = run_optimisation(settings(count=1_000, NA_cm3=(5e16, 1e17, "cm⁻³")), model)
    for name in SECTIONS:
        a = opened(run)
        widget(a.button_group, f"section_{run.id}").set_value(name).run()
        assert not a.exception, name


def test_one_variable_input_has_no_pairs(model):
    middle = {p.key: (p.low, p.low, p.unit) for p in PARAMETERS} | {"Se_x": (0.2, 0.2, "fraction"), GAP: (1.41, 1.41, "eV"), "Lifetime_ns": (1.0, 10.0, "ns"), "Mu_p_cm2Vs": (10.0, 10.0, "cm²/V·s")}
    run = run_optimisation(settings(count=300, **middle), model)
    a = opened(run)
    assert "Interactions" not in widget(a.button_group, f"section_{run.id}").options
    for name in ("Influence", "Response", "Materials", "Reliability", "Downloads"):
        widget(a.button_group, f"section_{run.id}").set_value(name).run()
        assert not a.exception, (name, [e.message for e in a.exception])
