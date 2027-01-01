"""Short sentences about a result, written by fixed rules from the numbers of this study. Observations only: possible physical readings are kept apart."""
from .analysis import NEAR_OPTIMUM, optimum, shape
from .formatting import number, with_unit
from .parameters import BY_KEY, GAP, OUTPUT_BY_KEY

# What the equations behind the simulations suggest. Shown as a possible reading, never as a result of the analysis.
READING = {
    "Se_x": "Selenium moves the band gap, and the gap moves voltage and current in opposite directions. The lifetime does not follow the selenium content in these data, so passivation of defects is not included.",
    GAP: "A smaller band gap absorbs more light and lowers the voltage, so the two effects work against each other.",
    "Thickness_um": "A thicker absorber collects more light until the carriers recombine before they reach the junction. The best thickness therefore depends on lifetime, mobility and doping.",
    "Lifetime_ns": "A longer lifetime means fewer bulk defects, so less recombination in all four outputs. Once other losses dominate, the gain becomes small.",
    "NA_cm3": "Doping raises the built-in voltage and lowers the resistance of the absorber, but it also narrows the depletion region that collects the current.",
    "Mu_p_cm2Vs": "The mobility ratio is kept, so the electron mobility changes together with the hole mobility. This curve shows the effect of both.",
    "Mu_ratio": "The hole mobility is kept, so this is the effect of the electron mobility alone.",
    "CBO_eV": "A cliff (negative offset) favours interface recombination. A high spike blocks electrons.",
    "S_interface_cms": "Faster interface recombination mainly costs voltage, and only as far as the band offset lets carriers meet there.",
    "Back_barrier_eV": "A barrier at the back contact holds holes back. It costs voltage and fill factor.",
    "T_front": "Transmission scales the light that enters the cell, so the current follows it almost in proportion.",
    "Rs_ohmcm2": "Series resistance costs fill factor, more at high current.",
}


def value_text(key, value, unit):
    return with_unit(BY_KEY[key].from_model(value, unit), unit, 3)


def curve(key, unit, x, y, output, name="The average"):
    """One sentence about the shape of a curve, x in training units."""
    f, o = shape(x, y, output, BY_KEY[key].log), OUTPUT_BY_KEY[output]
    amount = lambda v: f"{v:.{o.decimals}f} {o.error_unit}"
    if f["kind"] == "unknown":
        return f"{o.symbol}: too few supported points to describe the curve."
    if f["kind"] == "flat":
        return f"{o.symbol}: hardly sensitive in your range. {name} changes by {amount(f['range'])}, less than the typical model error of {o.typical_error:g} {o.error_unit}."
    best = optimum(x, y, BY_KEY[key].log)
    if f["kind"] == "peak":
        region = f"Values from {value_text(key, best['low'], unit)} to {value_text(key, best['high'], unit)} stay within {NEAR_OPTIMUM:g}% of it."
        return f"{o.symbol}: highest at about {value_text(key, best['x'], unit)}, inside your range, and lower on both sides. {region}"
    if f["kind"] == "valley":
        return f"{o.symbol}: falls and rises again, so it is lowest inside your range."
    word = "rises" if f["kind"] == "rising" else "falls"
    tail = ", and levels off towards the upper end" if f["levels_off"] else ", and changes mainly in the upper part" if f["starts_late"] else ""
    return f"{o.symbol}: {word} by {amount(abs(f['end'] - f['start']))} over your range, from {f['start']:.{o.decimals}f} to {f['end']:.{o.decimals}f}{tail}."


def best_point(key, unit, x, y, output):
    """Where a curve is highest: {text, x, value, region, edge}."""
    b, o = optimum(x, y, BY_KEY[key].log), OUTPUT_BY_KEY[output]
    if b is None:
        return None
    place = "end of the range, so the true optimum may lie outside" if b["at_edge"] else "inside the range"
    return {"x": b["x"], "value": b["value"], "where": value_text(key, b["x"], unit), "region": f"{value_text(key, b['low'], unit)} to {value_text(key, b['high'], unit)}" if b["low"] < b["high"] else "only this point", "place": place, "broad": b["broad"],
            "text": f"{b['value']:.{o.decimals}f}{'%' if o.unit == '%' else ' ' + o.unit}"}


def crossing(key, unit, c, a, b, output):
    first, second = (a, b) if c["before"] == "a" else (b, a)
    certain = "" if c["clear"] else f" One of the two leads is smaller than the typical model error ({OUTPUT_BY_KEY[output].typical_error:g} {OUTPUT_BY_KEY[output].error_unit}), so this change is not certain."
    return f"{first} is ahead of {second} below {value_text(key, c['x'], unit)}. Above it the order is reversed.{certain}"


def population(response):
    """Honest note if different configurations are averaged along the curve."""
    used, every = response.valid, len(response.base)
    if not response.population_changes:
        return (f"{every} of {every + response.left_out} reference configurations are averaged, the same ones at every point. The others fail a physical check somewhere along the curve, mostly because their current falls to zero."
                if response.left_out else None)
    return (f"Between {used.min():,} and {used.max():,} of {every:,} reference configurations are valid at each point. So the curve adds up the average change of the same configurations from point to point "
            "(accumulated local effects); a plain average would also show the change of the population.")


def joint(share, name1, name2, output):
    if share is None:
        return "Part of the map has no supported prediction, so the strength of the interaction is not calculated here."
    symbol = OUTPUT_BY_KEY[output].symbol
    level = "almost independently" if share < 0.01 else "mostly independently" if share < 0.05 else "clearly together" if share < 0.2 else "strongly together"
    return f"{name1} and {name2} act {level} on {symbol}: two separate effects explain {100 * (1 - share):.0f}% of the variation in this map, the remaining {number(100 * share, 2)}% needs both inputs."
