"""Numbers as text, for the screen and the PDF."""
import math

_UP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def number(value, digits=4):
    """Up to 'digits' significant digits; very large and very small values as powers of ten."""
    value = float(value)
    if value == 0 or not math.isfinite(value):
        return "0" if value == 0 else str(value)
    exponent = math.floor(math.log10(abs(value)))
    if -4 < exponent < 5:
        text = f"{value:,.{max(0, digits - 1 - exponent)}f}"
        text = text.rstrip("0").rstrip(".") if "." in text else text
    else:
        mantissa = f"{value / 10 ** exponent:.{digits - 1}f}".rstrip("0").rstrip(".")
        if mantissa in ("10", "-10"):
            mantissa, exponent = mantissa[:-1], exponent + 1
        power = f"10{str(exponent).translate(_UP)}"
        text = power if mantissa == "1" else f"{mantissa} × {power}"
    return text.replace("-", "−")


def with_unit(value, unit, digits=4):
    if unit == "%":
        return f"{number(value, digits)}%"
    return number(value, digits) if unit in ("fraction", "ratio") else f"{number(value, digits)} {unit}"


def output(value, out):
    return f"{value:.{out.decimals}f}"


def output_with_unit(value, out):
    return output(value, out) + ("%" if out.unit == "%" else f" {out.unit}")
