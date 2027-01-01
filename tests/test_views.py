"""Every section of the results with the real application and the real model."""
import pytest
from conftest import settings
from views import SECTIONS, opened, widget, words

from src.pipeline import run_optimisation


@pytest.fixture(scope="module")
def study(model):
    return run_optimisation(settings(count=1_000), model)


@pytest.mark.parametrize("name", SECTIONS)
def test_every_section(study, name):
    a = opened(study)
    widget(a.button_group, f"section_{study.id}").set_value(name).run()
    assert not a.exception, [e.message for e in a.exception]
    assert study.id in words(a)
