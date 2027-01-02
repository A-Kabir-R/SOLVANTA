import numpy as np
import pandas as pd
import pytest
from conftest import settings

from src import alternatives, analysis, films, reference, robust
from src.alternatives import choices, reference_row
from src.optimisation import pareto_rows
from src.parameters import DIRECT, GAP, GAP_MARGIN, OUTPUT_BY_KEY, REBUILT, TARGETS, band_gap
from src.pipeline import run_optimisation
from src.validation import IN_DOMAIN, classify


@pytest.fixture(scope="module")
def wide(model):
    return run_optimisation(settings(count=1_500, seed=3), model)


# --- films --------------------------------------------------------------------------------------------------------------------------------------------

def test_film_presets():
    assert [(f.name, f.se, f.thickness_um, f.optical_gap) for f in films.FILMS] == [("C-103", 0.24, 0.57, 1.42), ("C-104", 0.17, 0.39, 1.48), ("C-105", 0.20, 0.298, 1.46)]
    assert "provisional" in films.BY_NAME["C-104"].note
    for f in films.FILMS:
        for reported in (False, True):
            X = films.preset(f, films.scaps_condition(f), reported)
            assert X[GAP][0] == (f.optical_gap if reported else pytest.approx(band_gap(f.se))) and abs(X[GAP][0] - band_gap(f.se)) <= GAP_MARGIN and classify(X)[0] == IN_DOMAIN


def test_films_meet_the_same_conditions(wide):
    key = "Lifetime_ns"
    x = analysis.grid(wide, key, 7)
    s = films.sweep(wide, key, x)
    others = [k for k in films.ELECTRICAL if k != key]
    a, b, c = (s[f.name].base for f in films.FILMS)
    assert a[others].equals(b[others]) and b[others].equals(c[others]) and len({len(r.base) for r in s.values()}) == 1
    X = a.copy()
    X[key] = x[3]
    assert s["C-103"].table(REBUILT).Mean[3] == pytest.approx(wide.model.predict(X)[REBUILT].mean())
    t = films.compare(wide, 200)
    assert t.table(REBUILT)["Best in (%)"].sum() == pytest.approx(100)
    d = t.pairs(REBUILT, 0.23).iloc[0]
    assert d["Mean difference"] == pytest.approx((t.Y["C-103"][REBUILT] - t.Y["C-104"][REBUILT]).mean()) and d[["First ahead (%)", "Second ahead (%)", "Equal (%)"]].sum() == pytest.approx(100)


def test_order_of_the_films_reverses_with_lifetime_as_in_scaps(wide):
    """SCAPS: C-105 is best at 0.3 ns (6.87 against 4.37%), C-103 at 10 ns (15.18 against 13.68%)."""
    x = analysis.grid(wide, "Lifetime_ns")
    s = films.sweep(wide, "Lifetime_ns", x, {f.name: films.scaps_condition(f) for f in films.FILMS})
    a, b = (s[n].table(REBUILT).Mean for n in ("C-103", "C-105"))
    found = analysis.crossings(x, a, b, True, 0.23)
    assert len(found) == 1 and found[0]["before"] == "b" and found[0]["clear"] and 2 < found[0]["x"] < 4


@pytest.mark.skipif(reference.results() is None, reason="data/scaps_results.csv is not part of this copy")
def test_only_exactly_matching_scaps_results_are_shown(model):
    for f in films.FILMS:
        base = films.preset(f, films.scaps_condition(f)).iloc[0].to_dict()
        hits = reference.matches(base, "Lifetime_ns")
        assert sorted(hits.Lifetime_ns) == [0.3, 2, 10]
        error = model.predict(hits[list(base)].reset_index(drop=True))[REBUILT].to_numpy() - hits[DIRECT].to_numpy(float)
        assert np.abs(error).max() < 0.5
        assert not len(reference.matches(base | {"T_front": 0.901}, "Lifetime_ns"))


@pytest.mark.skipif(reference.results() is None, reason="data/scaps_results.csv is not part of this copy")
def test_validation_scores_equal_the_research_report(model):
    """Average errors of PCE, direct and rebuilt, as shown on the page Model and Limits."""
    for name, rows, direct, rebuilt in (("Benchmark", 996, 0.266, 0.228), ("C", 509, 0.287, 0.241), ("E", 192, 0.243, 0.191), ("D_thickness", None, 0.346, 0.305), ("D_lifetime", None, 0.373, 0.448), ("D_joint", None, 1.748, 1.823)):
        t = reference.compare(model, name)[0].set_index("Output")
        assert t.MAE[DIRECT] == pytest.approx(direct, abs=6e-4) and t.MAE[REBUILT] == pytest.approx(rebuilt, abs=6e-4) and (rows is None or t.Rows.iloc[0] == rows)
    doping = reference.compare(model, "D_doping")[0].set_index("Output")
    assert doping.MAE["Voc_V"] == pytest.approx(0.0704, abs=1e-4) and doping.MAE["FF_pct"] == pytest.approx(5.64, abs=0.01)


# --- robust designs -----------------------------------------------------------------------------------------------------------------------------------

def test_robust_designs_against_a_direct_calculation(wide):
    r = robust.evaluate(wide, ["Se_x", GAP, "Thickness_um"], ("mean", "p10", "Voc_V"), designs=16, scenarios=32)
    i = 5
    X = pd.concat([r.designs.iloc[[i]]] * len(r.scenarios), ignore_index=True)
    X[r.uncertain_inputs] = r.scenarios.to_numpy()
    Y = wide.model.predict(X)
    y = Y[REBUILT].to_numpy()
    for c, v in {"mean": y.mean(), "median": np.median(y), "sd": y.std(ddof=1), "p10": np.percentile(y, 10), "worst": y.min(), "Voc_V": Y.Voc_V.mean()}.items():
        assert r.table[c][i] == pytest.approx(v, rel=1e-9), c
    V = r.table[["mean", "p10", "Voc_V"]].to_numpy()
    assert r.pareto.tolist() == pareto_rows(V).tolist() and r.chosen in r.pareto
    loss = (V.max(0) - V) / np.ptp(V, axis=0)
    assert loss[r.chosen].max() == pytest.approx(loss.max(1).min())
    assert set(r.design_inputs).isdisjoint(r.uncertain_inputs) and r.left_out + len(r.scenarios) == 32


def test_small_spread_is_better():
    T = pd.DataFrame({"mean": [10.0, 9.0, 8.0], "sd": [3.0, 1.0, 2.0]})
    front, chosen = robust.choose(T, ["mean", "sd"])
    assert front.tolist() == [0, 1] and chosen == 1


def test_robust_design_needs_both_kinds_of_inputs(wide):
    with pytest.raises(analysis.Unavailable):
        robust.evaluate(wide, [])
    with pytest.raises(analysis.Unavailable):
        robust.evaluate(wide, wide.settings.variable)


# --- alternatives -------------------------------------------------------------------------------------------------------------------------------------

def test_alternatives_are_different_and_described_truthfully(model):
    for objectives in (("Voc_V", "Jsc_mAcm2", "FF_pct", REBUILT), (REBUILT,), ("Voc_V", "Jsc_mAcm2"), (DIRECT, "FF_pct")):
        r = run_optimisation(settings(count=1_200, objectives=objectives), model)
        found = choices(r)
        assert len({c.row for c in found}) == len(found) == len({c.title for c in found}) == len({c.brief for c in found}) and found[0].row == reference_row(r)
        Y = r.outputs[r.eligible]
        for c in found:
            assert r.eligible[c.row] and c.why
            better = (Y[list(objectives)] >= r.outputs[list(objectives)].iloc[c.row]).all(axis=1) & (Y[list(objectives)] > r.outputs[list(objectives)].iloc[c.row]).any(axis=1)
            assert c.pareto == (not better.any())
            for k in objectives:
                if f"Best {OUTPUT_BY_KEY[k].symbol}" in c.title.split(" + "):
                    assert r.outputs[k].iloc[c.row] == Y[k].max()


STUDIES = {"all objectives": {"seed": 3}, "other seed and count": {"count": 3_000, "seed": 1}, "two objectives": {"objectives": ("Voc_V", "Jsc_mAcm2")}, "direct PCE": {"objectives": (DIRECT, "Jsc_mAcm2")},
           "one objective": {"objectives": (REBUILT,)}, "few candidates": {"count": 40, "seed": 4},
           "film C-105": {"count": 3_000, "Se_x": (0.2, 0.2, "fraction"), "Eg_eV": (1.4164, 1.4164, "eV"), "Thickness_um": (0.298, 0.298, "µm")}, "other ranges": {"Lifetime_ns": (1.0, 5.0, "ns")}}


@pytest.mark.parametrize("name", STUDIES)
def test_gains_sacrifices_and_titles_follow_the_predictions(model, name):
    r = run_optimisation(settings(**STUDIES[name]), model)
    best, others, reference = alternatives.designs(r), alternatives.trades(r), reference_row(r)
    assert best[0].row == reference and {c.row for c in best}.isdisjoint(c.row for c in others) and len(others) <= 4
    assert {x for c in best for x, _ in c.roles} >= {f"Best {OUTPUT_BY_KEY[k].symbol}" for k in r.settings.objectives}
    assert all(c.row in r.optimum.alternatives for c in others) and len({c.text for c in others}) == len(others)
    for c in others:
        change = alternatives.changes(r, c.row)
        assert change[3].out.key == r.settings.efficiency                       # the efficiency that is used for ranking
        for x in change:
            exact = r.outputs[x.out.key].iloc[c.row] - r.outputs[x.out.key].iloc[reference]
            assert x.value == exact and x.kind == ("same" if round(abs(exact), x.out.decimals) == 0 else "gain" if exact > 0 else "loss")
            assert float(x.amount) == pytest.approx(abs(exact) * (1000 if x.out.key == "Voc_V" else 1), abs=0.51 if x.out.key == "Voc_V" else 0.051)
        words, kinds = alternatives.WORDS, {x.out.key: x for x in change}
        benefit, compromise = c.text.split(" with ")[0], c.text.split(" with ")[-1].split(",")[0]
        assert any(words[k] in benefit and x.kind == "gain" and x.errors > 1 for k, x in kinds.items()) and any(words[k] in compromise and x.kind == "loss" for k, x in kinds.items())
        assert "(2)" not in c.title and alternatives.usefulness(r, c.row)
    if not others:
        assert ("only one objective" if len(r.settings.objectives) == 1 else "No other candidate") in alternatives.no_trades(r)


def test_titles_of_similar_alternatives_differ_by_their_numbers():
    voc, jsc, ff, pce = (OUTPUT_BY_KEY[k] for k in ("Voc_V", "Jsc_mAcm2", "FF_pct", REBUILT))
    make = lambda *v: [alternatives.Change(o, x, p) for o, (x, p) in zip((voc, jsc, ff, pce), v)]
    a, b = make((-0.05, -5), (1.0, 3), (0.01, 0), (-1, -4)), make((-0.06, -6), (1.5, 5), (0.04, 0), (-1.2, -5))
    assert alternatives.describe(a) == alternatives.describe(b) == "Higher current with reduced voltage, fill factor maintained"
    assert alternatives._titles([a, b]) == ["Higher current (by 1.00 mA/cm²) with reduced voltage (by 50 mV), fill factor maintained", "Higher current (by 1.50 mA/cm²) with reduced voltage (by 60 mV), fill factor maintained"]
    assert alternatives.describe(make((0.02, 2), (-0.1, -0.4), (0, 0), (0.3, 2))) == "Moderately higher voltage and efficiency with slightly reduced current, fill factor maintained"
    assert alternatives.describe(make((0, 0), (1, 3), (0, 0), (0.1, 1))) == "Higher current without a visible loss"
    assert [(x.signed, x.unit) for x in a] == [("−50", "mV Voc"), ("+1.00", "mA/cm² Jsc"), ("±0.0", "FF points"), ("−1.00", "PCE points")]


def test_few_candidates_give_few_alternatives(model):
    r = run_optimisation(settings(count=1, seed=2), model)
    if r.optimum is None:
        pytest.skip("the only candidate is not plausible")
    assert len(choices(r)) == 1 and choices(r)[0].row == 0 and "(+" in choices(r)[0].brief


def test_tolerance_is_the_tenth_percentile_of_deviating_cells(wide):
    rows = [wide.optimum.balanced]
    low = robust.tolerance(wide, rows, REBUILT)
    assert low.shape == (1,) and 0 < low[0] < wide.outputs[REBUILT].iloc[rows[0]] + 1 and [o.key for o in TARGETS][3] == REBUILT
