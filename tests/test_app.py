"""The real application with the real model, driven without a browser."""
from unittest.mock import patch

import pytest
from conftest import ROOT
from streamlit.testing.v1 import AppTest

from src.parameters import REBUILT


def click(app, key):
    next(b for b in app.button if b.key == key).click()
    return app.run()


def widget(kind, key):
    return next(w for w in kind if w.key == key)


@pytest.fixture
def app():
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not a.exception
    return click(a, "start")


def test_unit_change_keeps_the_physical_value(app):
    widget(app.selectbox, "unit_Thickness_um").set_value("nm").run()
    assert (widget(app.number_input, "min_Thickness_um").value, widget(app.number_input, "max_Thickness_um").value) == (180, 3300)
    widget(app.number_input, "max_Thickness_um").set_value(600.0).run()
    widget(app.selectbox, "unit_Thickness_um").set_value("µm").run()
    assert widget(app.number_input, "max_Thickness_um").value == 0.6
    click(app, "continue")
    click(app, "go_parameters")                                 # the entries survive a change of view
    assert widget(app.number_input, "max_Thickness_um").value == 0.6 and not app.exception


def test_invalid_range_blocks_the_next_step(app):
    widget(app.number_input, "min_Lifetime_ns").set_value(80.0).run()
    assert widget(app.button, "continue").disabled and app.error and not app.exception
    click(app, "go_objectives")                                 # also when the step is opened from the top bar
    assert widget(app.button, "evaluate").disabled and any("Carrier lifetime" in e.value for e in app.error)


def test_band_gap_is_entered_and_checked_against_the_composition(app):
    assert (widget(app.number_input, "min_Eg_eV").value, widget(app.number_input, "max_Eg_eV").value) == (1.34, 1.51)
    page = lambda: " ".join(str(getattr(e, "body", "")) for e in app.main)
    assert "shift" not in page().lower() and "for your selenium content" not in page()
    for key in ("min_Se_x", "max_Se_x"):
        widget(app.number_input, key).set_value(0.24).run()
    assert "1.35 to 1.47 eV for your selenium content" in page()
    for key in ("max_Eg_eV", "min_Eg_eV"):
        widget(app.number_input, key).set_value(1.5).run()
    assert "more than 0.06 eV away" in page() and not widget(app.button, "continue").disabled
    click(app, "continue")
    assert any("Extrapolation risk" in w.value for w in app.warning) and not app.exception


def test_count_controls_stay_together(app):
    click(app, "continue")
    number, slider = widget(app.number_input, "count_number"), widget(app.slider, "count_slider")
    assert number.value == slider.value == 10_000
    number.set_value(12_345).run()
    assert widget(app.slider, "count_slider").value == 12_345 and widget(app.button, "evaluate").label == "Evaluate 12,345 candidates"
    widget(app.slider, "count_slider").set_value(3_000).run()
    assert widget(app.number_input, "count_number").value == 3_000
    widget(app.number_input, "count_number").set_value(200_000).run()       # refused, not reduced
    assert widget(app.button, "evaluate").disabled and any("100,000" in e.value for e in app.error)


def test_complete_run(app):
    widget(app.selectbox, "unit_Lifetime_ns").set_value("µs").run()
    click(app, "continue")
    widget(app.number_input, "count_number").set_value(1_234).run()
    click(app, "evaluate")
    run = app.session_state["run"]
    assert not app.exception and app.session_state["view"] == "results"
    assert len(run.outputs) == run.settings.count == 1_234 and run.settings.entered["Lifetime_ns"][2] == "µs"
    page = " ".join(str(getattr(e, "body", "")) + str(getattr(e, "value", "")) for e in app.main)
    assert f"{run.outputs[REBUILT][run.eligible].max():.2f}" in page and "1,234" in page
    click(app, "go_objectives")
    widget(app.number_input, "seed_number").set_value(99).run()
    click(app, "go_results")
    assert any("changed the settings" in i.value for i in app.info)


def test_no_objective_blocks_the_run(app):
    click(app, "continue")
    for key in ("obj_Voc_V", "obj_Jsc_mAcm2", "obj_FF_pct", "obj_PCE_from_Voc_Jsc_FF_pct"):
        widget(app.checkbox, key).uncheck().run()
    assert widget(app.button, "evaluate").disabled and any("at least one objective" in e.value for e in app.error)


def test_too_little_memory_is_reported(app):
    click(app, "continue")
    with patch("src.pipeline.run_optimisation", side_effect=MemoryError):
        click(app, "evaluate")
    assert any("enough free memory" in e.value for e in app.error) and app.session_state["run"] is None


def test_model_is_loaded_once(app):
    import streamlit as st

    from src import model_loader
    st.cache_resource.clear()
    with patch.object(model_loader, "load_model", wraps=model_loader.load_model) as load:
        click(app, "continue")
        widget(app.number_input, "count_number").set_value(1_000).run()
        for _ in range(3):
            click(app, "evaluate")
            click(app, "go_objectives")
    assert load.call_count == 1
