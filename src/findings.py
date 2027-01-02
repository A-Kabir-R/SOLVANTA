"""Short sentences about a result, written by fixed rules from the numbers of this study. Observations only: possible physical readings are kept apart."""
from .analysis import NEAR_OPTIMUM, optimum, shape
from .formatting import number, output_with_unit, with_unit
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


def value_range(key, a, b, unit):
    """'0.1 to 100 ns': the unit only once."""
    first, last = value_text(key, a, unit), value_text(key, b, unit)
    tail = f" {unit}"
    return f"{first.removesuffix(tail) if last.endswith(tail) else first} to {last}"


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


def amount(output, v, sign=False):
    """A difference of an output as text. Voltages in mV."""
    o = OUTPUT_BY_KEY[output]
    text, unit = (f"{abs(v) * 1000:.0f}", "mV") if o.unit == "V" else (f"{abs(v):.{o.decimals}f}", o.error_unit)
    return f"{('+' if v > 0 else '−') if sign and float(text) else ''}{text} {unit}"


def course(key, unit, row, turns, output):
    """What an average curve does from its start to its end, as a phrase. row, turns: from analysis.effects()."""
    o = OUTPUT_BY_KEY[output]
    if row.Flat:
        return "hardly changes"
    up = turns[0]["kind"] == "maximum" if turns else row.Change > 0
    if not turns:
        return ("rises" if up else "falls") + (", levels off towards the upper end" if row.Levels_off else ", mainly in the upper part" if row.Starts_late else "")
    steps = [f"{'rises' if q['kind'] == 'maximum' else 'falls'} to {output_with_unit(q['value'], o)} at {value_text(key, q['x'], unit)}" for q in turns]
    return ", ".join(steps) + f", then {'falls' if turns[-1]['kind'] == 'maximum' else 'rises'} by {amount(output, turns[-1]['after'])}"


def conditional(key, unit, second, names, e, output):
    """Reading of several average curves: (headline, sentences). names: the held values of the second input. Only numbers from analysis.effects() are used."""
    o, t, size = OUTPUT_BY_KEY[output], e.table, e.typical_error
    s, k, c = o.symbol, BY_KEY[key].name.lower(), BY_KEY[second].name.lower() if second else None
    rows = list(zip(names, t.itertuples(), e.turns))
    up, down, still = ([n for n, r, _ in rows if f(r.Change)] for f in (lambda v: v > size, lambda v: v < -size, lambda v: abs(v) <= size))
    held = f" at {'an' if c[0] in 'aeiou' else 'a'} {c} of" if second else ""
    changes = [f"{amount(output, r.Change, True)}" + (f"{held if i == 0 else ' at'} {n}" if second else "") for i, (n, r, _) in enumerate(rows)]
    notes = [f"Increasing {k} from {value_range(key, *e.interval, unit)} changes the average predicted {s} by {_list(changes)}."]
    equal = f" At {_list(still)}, both ends differ by less than the typical model error." if still else ""
    if up and down:
        notes.append(f"The direction reverses: overall, {s} rises at {_list(up)} but falls at {_list(down)}.{equal}")
    elif (up or down) and second:
        notes.append(f"Overall, {s} {'rises' if up else 'falls'} " + (f"at {_list(up or down)}.{equal}" if still else "in every case."))
    if e.interaction in ("weak", "clear") and not (up and down):
        notes.append(_strength(c, names, t, output, any(e.turns)))
    for n, r, turns in rows:
        if turns:
            small = min(min(q["before"], q["after"]) for q in turns) < size
            notes.append((f"At {n}, {s} " if second else f"{s} ") + course(key, unit, r, turns, output) + "." + (" A turn smaller than the typical model error is uncertain." if small else ""))
    flat = [n for n, r, turns in rows if r.Levels_off and not turns and not r.Flat]
    if flat:
        notes.append(("In every case the" if second and len(flat) == len(rows) else f"At {_list(flat)}, the" if second else "The") + f" curve levels off: near the upper end of the range, a further increase changes {s} only a little.")
    mixed = [(n, f"{r.Share_rising:.0%}") for n, r, _ in rows if not r.Flat and 0.1 < r.Share_rising < 0.9]
    if mixed:
        notes.append(f"Not every configuration follows the average: {s} ends higher for " + _list(share + (" of them" if i == 0 else "") + (f" at {n}" if second else "") for i, (n, share) in enumerate(mixed)) + ", and lower for the rest.")
    if not e.complete:
        notes.append(f"All comparisons use {value_range(key, *e.interval, unit)}, the part of your range that has a supported prediction in every condition.")
    if not second:
        return (f"{s} hardly reacts to {k}." if t.Flat.all() else None), notes
    gap = f"The curves are up to {amount(output, e.apart)} away from parallel, and the typical model error is {amount(output, size)}."
    name = BY_KEY[key].name
    if e.interaction is None:
        return None, notes
    if t.Flat.all():
        return f"{s} hardly reacts to {k}, whatever the {c}.", notes
    if e.interaction == "none":
        return f"{name} acts on {s} almost independently of {c}.", [*notes, f"No meaningful interaction was found. {gap}"]
    if e.interaction == "weak":
        return f"The effect of {k} on {s} depends at most slightly on {c}.", [*notes, f"An interaction is possible but small. {gap}"]
    return (f"{name} changes {s} in opposite directions, depending on {c}." if up and down else f"The effect of {k} on {s} depends on {c}."), [*notes, f"This suggests an interaction of the two inputs in the model. {gap}"]


def _strength(c, names, t, output, turning):
    """How the size of the effect follows the second input, in absolute numbers, and in percent if that gives another order."""
    def order(v):
        v = list(v)
        return "stronger" if all(x < y for x, y in zip(v, v[1:])) else "weaker" if all(x > y for x, y in zip(v, v[1:])) else None
    kind = order(t.Span)
    text = f"The effect becomes {kind} with increasing {c}" if kind else f"The effect is largest at {names[int(t.Span.argmax())]}"
    text += (f": from its lowest to its highest point, the curve covers {_list(f'{amount(output, v)} at {n}' for n, v in zip(names, t.Span))}" if turning else "") + "."
    percent = t.Percent.abs()
    if percent.notna().all() and order(percent) != kind:
        text += f" In percent of the starting value the order is different: {_list(f'{v:.0f}% at {n}' for n, v in zip(names, percent))}."
    return text


def _list(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def joint(share, name1, name2, output):
    if share is None:
        return "Part of the map has no supported prediction, so the strength of the interaction is not calculated here."
    symbol = OUTPUT_BY_KEY[output].symbol
    level = "almost independently" if share < 0.01 else "mostly independently" if share < 0.05 else "clearly together" if share < 0.2 else "strongly together"
    return f"{name1} and {name2} act {level} on {symbol}: two separate effects explain {100 * (1 - share):.0f}% of the variation in this map, the remaining {number(100 * share, 2)}% needs both inputs."
