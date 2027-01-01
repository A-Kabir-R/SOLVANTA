import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model_loader import load_model  # noqa: E402
from src.parameters import PARAMETERS, TARGETS  # noqa: E402
from src.pipeline import Settings, run_optimisation  # noqa: E402

ALL = tuple(o.key for o in TARGETS)


def settings(count=2_000, objectives=ALL, seed=7, extrapolate=False, **changes):
    entered = {p.key: (p.low, p.high, p.unit) for p in PARAMETERS} | changes
    return Settings(entered, objectives, count, seed, extrapolate)


@pytest.fixture(scope="session")
def model():
    return load_model()


@pytest.fixture(scope="session")
def run(model):
    """A run with other units, one fixed input and all four objectives."""
    return run_optimisation(settings(Thickness_um=(200.0, 3000.0, "nm"), NA_cm3=(1e20, 3e22, "m⁻³"), Se_x=(10.0, 30.0, "%"), Rs_ohmcm2=(1.0, 1.0, "Ω·cm²")), model)
