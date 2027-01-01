import io
import zipfile

import pandas as pd
from conftest import settings

from src import charts
from src.exporting import study_zip
from src.parameters import REBUILT
from src.pipeline import run_optimisation


def test_study_archive(model):
    """The archive opens, and every table in it can be read and has rows."""
    study = run_optimisation(settings(count=1_000), model)
    z = zipfile.ZipFile(io.BytesIO(study_zip(study, {})))
    assert z.testzip() is None and any(n.endswith(".csv") for n in z.namelist())
    for n in z.namelist():
        if n.endswith(".csv"):
            assert len(pd.read_csv(io.BytesIO(z.read(n)), comment="#")), n


def test_figures_in_both_formats(model):
    study = run_optimisation(settings(count=1_000), model)
    chart = charts.histogram(study.outputs[REBUILT].to_numpy()[study.eligible], REBUILT)
    both = charts.both_pictures(chart)
    assert both["png"] == charts.picture(chart, "png") and both["svg"] == charts.picture(chart, "svg")
    assert both["png"].startswith(b"\x89PNG") and b"<svg" in both["svg"][:200]
