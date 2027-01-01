"""Single prediction, SCAPS collection and information pages."""
import pandas as pd
import pytest
from conftest import settings
from views import click, opened, widget, words

from src import reference
from src.parameters import REBUILT
from src.pipeline import run_optimisation


@pytest.fixture(scope="module")
def study(model):
    return run_optimisation(settings(count=1_000), model)


def test_the_collection_keeps_its_content(study):
    a = opened(study)
    add = [b.key for b in a.button if b.key and b.key.startswith("add_")]
    assert add
    click(a, add[0])
    config = next(iter(a.session_state["collection"].values()))
    row = config.candidate - 1
    assert config.inputs == study.inputs.iloc[row].to_dict() and widget(a.button, add[0]).disabled         # exact values, and no duplicate
    widget(a.button_group, f"section_{study.id}").set_value("Distribution").run()                          # another view does not touch it
    click(a, "go_collection")
    assert config.id in words(a) and "SCAPS Collection (1)" in [b.label for b in a.button]
    widget(a.text_input, f"name_{config.id}").set_value("My cell").run()
    assert a.session_state["collection"][config.id].name == "My cell" and list(a.session_state["collection"]) == [config.id]
    click(a, f"remove_{config.id}")
    assert not a.session_state["collection"] and "collection is empty" in words(a)


def test_single_prediction(model):
    a = opened(view="predict")
    box = widget(a.selectbox, "single_start")
    assert sum("C-10" in o for o in box.options) >= 3
    box.set_value(next(o for o in box.options if "C-104" in o)).run()
    click(a, "single_fill")
    assert a.session_state["single"]["Thickness_um"] == pytest.approx(0.39)
    widget(a.selectbox, "one_unit_Thickness_um").set_value("nm").run()
    assert widget(a.number_input, "one_Thickness_um").value == pytest.approx(390) and not a.exception
    expected = model.predict(pd.DataFrame([dict(a.session_state["single"])]))[REBUILT][0]
    assert f"{expected:.2f}" in words(a)
    widget(a.number_input, "one_Thickness_um").set_value(3900.0).run()                                     # beyond the range: shown after an acknowledgement only
    assert not a.exception and any(c.key and c.key.startswith("accept_") for c in a.checkbox)


def test_information_pages():
    a = opened(view="model")
    box = widget(a.button_group, "info_section")
    for name in box.options:
        widget(a.button_group, "info_section").set_value(name).run()
        assert not a.exception, name


def test_everything_works_without_the_scaps_results(study, monkeypatch, tmp_path):
    """A public copy does not contain data/scaps_results.csv."""
    clear = lambda: [f.cache_clear() for f in (reference.results, reference._scores)]
    monkeypatch.setattr(reference, "FILE", tmp_path / "missing.csv")
    clear()
    try:
        a = opened(study)
        for name in ("Response", "Materials", "Reliability", "Downloads"):
            widget(a.button_group, f"section_{study.id}").set_value(name).run()
            assert not a.exception, (name, [e.message for e in a.exception])
        a = opened(view="model")
        widget(a.button_group, "info_section").set_value("Validation").run()
        assert not a.exception and any("not part of this installation" in i.value for i in a.info)
    finally:
        clear()
