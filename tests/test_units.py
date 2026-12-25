import numpy as np
import pytest

from src.parameters import BY_KEY, PARAMETERS
from src.unit_conversion import UNITS, UnitError, convert


@pytest.mark.parametrize("value, quantity, a, b, expected", [
    (180, "length", "nm", "µm", 0.18), (0.5, "length", "µm", "nm", 500), (0.0033, "length", "mm", "µm", 3.3),
    (300, "time", "ps", "ns", 0.3), (0.05, "time", "µs", "ns", 50), (2e-9, "time", "s", "ns", 2), (5e-6, "time", "ms", "ns", 5),
    (1e21, "concentration", "m⁻³", "cm⁻³", 1e15), (3e16, "concentration", "cm⁻³", "m⁻³", 3e22),
    (0.01, "mobility", "m²/V·s", "cm²/V·s", 100), (1e4, "velocity", "m/s", "cm/s", 1e6),
    (-60, "energy", "meV", "eV", -0.06), (0.3, "energy", "eV", "meV", 300),
    (24, "fraction", "%", "fraction", 0.24), (0.95, "fraction", "fraction", "%", 95),
    (1000, "area_resistance", "mΩ·cm²", "Ω·cm²", 1),
    (25, "temperature", "°C", "K", 298.15), (300, "temperature", "K", "°C", 26.85), (-273.15, "temperature", "°C", "K", 0)])
def test_known_examples(value, quantity, a, b, expected):
    assert convert(value, quantity, a, b) == pytest.approx(expected, rel=1e-14, abs=1e-14)
    assert convert(np.array([value, value]), quantity, a, b) == pytest.approx([expected] * 2, rel=1e-12, abs=1e-12)


def test_every_unit_converts_back():
    for quantity, units in UNITS.items():
        for a in units:
            for b in units:
                assert convert(convert(1.7, quantity, a, b), quantity, b, a) == pytest.approx(1.7, rel=1e-13)


def test_wrong_units_are_rejected():
    for quantity, unit in (("length", "eV"), ("energy", "nm"), ("ratio", "%"), ("length", "cm")):
        with pytest.raises(UnitError):
            convert(1, quantity, unit, unit)
    with pytest.raises(UnitError):
        convert(1, "mass", "g", "g")


def test_every_input_offers_its_training_unit():
    for p in PARAMETERS:
        assert p.unit in p.units and p.to_model(p.low, p.unit) == p.low
    assert BY_KEY["Mu_ratio"].units == ["ratio"]


def test_trained_limits_are_hit_exactly_in_every_unit():
    """180 nm must not count as slightly less than 0.18 µm."""
    from src.validation import beyond_training
    for p in PARAMETERS:
        for unit in p.units:
            lo, hi = (float(f"{p.from_model(v, unit):.12g}") for v in (p.low, p.high))
            assert beyond_training(p.key, p.to_model(lo, unit), p.to_model(hi, unit)) is None, (p.key, unit)
