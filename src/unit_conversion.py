"""Units and conversions. Every unit is stored as  base value = value * factor + offset.

Only units of the same physical quantity can be converted into each other; anything else raises UnitError.
"""
from decimal import Decimal, getcontext

import numpy as np

getcontext().prec = 40


class UnitError(ValueError):
    """The unit is unknown, or the two units do not measure the same quantity."""


# quantity: {unit: (factor, offset)}. Factors are text so that they stay exact decimals.
UNITS = {
    "length": {"nm": ("1e-3", "0"), "µm": ("1", "0"), "mm": ("1e3", "0")},
    "time": {"ps": ("1e-3", "0"), "ns": ("1", "0"), "µs": ("1e3", "0"), "ms": ("1e6", "0"), "s": ("1e9", "0")},
    "concentration": {"cm⁻³": ("1", "0"), "m⁻³": ("1e-6", "0")},
    "mobility": {"cm²/V·s": ("1", "0"), "m²/V·s": ("1e4", "0")},
    "velocity": {"cm/s": ("1", "0"), "m/s": ("1e2", "0")},
    "energy": {"eV": ("1", "0"), "meV": ("1e-3", "0")},
    "area_resistance": {"Ω·cm²": ("1", "0"), "mΩ·cm²": ("1e-3", "0")},
    "fraction": {"fraction": ("1", "0"), "%": ("1e-2", "0")},
    "ratio": {"ratio": ("1", "0")},
    # No input of the current model is a temperature (it is fixed at 300 K). Kept for later models: Celsius needs an offset, not a factor.
    "temperature": {"K": ("1", "0"), "°C": ("1", "273.15")},
}


def options(quantity):
    return list(UNITS[quantity])


def _entry(quantity, unit):
    if quantity not in UNITS:
        raise UnitError(f"Unknown quantity: {quantity!r}")
    if unit not in UNITS[quantity]:
        raise UnitError(f"{unit!r} is not a unit of {quantity}. Allowed: {', '.join(UNITS[quantity])}")
    return tuple(Decimal(v) for v in UNITS[quantity][unit])


def convert(value, quantity, from_unit, to_unit):
    """Convert one number or an array. Single numbers use exact decimals, so 180 nm becomes 0.18 µm and not 0.18000000000000002."""
    f1, o1 = _entry(quantity, from_unit)
    f2, o2 = _entry(quantity, to_unit)
    if from_unit == to_unit:
        return value
    if np.ndim(value) == 0:
        return float((Decimal(repr(float(value))) * f1 + o1 - o2) / f2)
    return np.asarray(value, float) * float(f1 / f2) + float((o1 - o2) / f2)
