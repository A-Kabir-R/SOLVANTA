"""Conditional responses: the numbers are calculated again in another way, and the sentences are checked against the numbers."""
import numpy as np
import pandas as pd
import pytest
from conftest import settings

from src import analysis, findings
from src import influence as inf
from src.parameters import BY_KEY, DIRECT, GAP, OUTPUT_BY_KEY, PARAMETERS, REBUILT, TARGETS, band_gap
from src.pipeline import run_optimisation

VOC, UNIT = "Voc_V", {p.key: p.unit for p in PARAMETERS}


@pytest.fixture(scope="module")
def study(model):
    return run_optimisation(settings(count=600, seed=2027), model)


def made(*curves, output=VOC):
    """Responses with given average curves over hole mobility, without a model."""
    x = np.geomspace(0.1, 100, 41)
    base = pd.DataFrame({"Mu_p_cm2Vs": [1.0]})
    return [analysis.Response("Mu_p_cm2Vs", x, base, {output: np.asarray(f(np.linspace(0, 1, 41)), float)[None]}, np.zeros(41), np.ones(41, int), 41) for f in curves]


def read(curves, output=VOC, names=("0.1 ns", "2 ns", "10 ns")):
    e = analysis.effects(curves, output, True)
    headline, notes = findings.conditional("Mu_p_cm2Vs", "cm²/V·s", "Lifetime_ns", names[:len(curves)], e, output)
    return e, headline, " ".join(notes)


# --- numbers of a real study ---------------------------------------------------------------------------------------------------------------------------

def test_held_values_are_low_medium_and_high_of_the_range(study):
    assert np.allclose(analysis.conditions(study, "Lifetime_ns"), 0.03 * (50 / 0.03) ** np.array([0.1, 0.5, 0.9]))      # logarithmic, as it is sampled
    assert np.allclose(analysis.conditions(study, "CBO_eV"), [-0.15, 0.05, 0.25])                                        # linear
    for v in analysis.conditions(study, GAP):
        assert (np.abs(v - band_gap(np.linspace(0.09, 0.36, 100))) < 0.06).all()                                         # fits every selenium content


@pytest.mark.parametrize("key, second", [("Mu_p_cm2Vs", "Lifetime_ns"), ("Se_x", GAP), (GAP, "Se_x"), (GAP, "Thickness_um"), ("NA_cm3", None)])
def test_every_point_is_the_average_over_the_same_candidates(study, key, second):
    values, curves = analysis.conditional(study, key, second)
    ok = [np.isfinite(r.Y[VOC]) for r in curves]
    for a in ok:
        both = a.any(0) & ok[0].any(0)
        assert all(r.base.drop(columns=[key, second or key, GAP]).equals(curves[0].base.drop(columns=[key, second or key, GAP])) for r in curves) and (a[:, both] == ok[0][:, both]).all()
    for v, r in zip(values, curves):
        for i in (0, 20, 40):
            if not r.valid[i]:
                continue
            X = r.base[np.isfinite(r.Y[VOC][:, i])].copy()
            if second:
                assert np.allclose(X[second], v)
            X[key] = r.x[i]
            Y = study.model.predict(X)
            assert np.allclose(Y.Voc_V * Y.Jsc_mAcm2 * Y.FF_pct / 100, r.Y[REBUILT][np.isfinite(r.Y[VOC][:, i]), i])
            if not r.population_changes:
                assert r.table(REBUILT).Mean[i] == pytest.approx((Y.Voc_V * Y.Jsc_mAcm2 * Y.FF_pct / 100).mean())


def test_a_held_band_gap_stays_when_the_selenium_content_changes(study):
    space, base = analysis.space_of(study), analysis.references(study, 5)
    assert (space.replace(base, "Se_x", 0.3, held=GAP)[GAP] == base[GAP]).all() and not np.allclose(space.replace(base, "Se_x", 0.3)[GAP], base[GAP])
    for one in (None, analysis.centre(study)):                                                            # Response section: average and one configuration
        for v, r in zip((1.36, 1.42), analysis.family(study, "Se_x", one, GAP, [1.36, 1.42])):
            i = int(np.flatnonzero(r.valid)[-1])
            X = r.base.assign(Se_x=r.x[i], Eg_eV=v)
            assert r.held == GAP and np.allclose(study.model.predict(X).Voc_V, r.Y[VOC][:, i])
            assert all(abs(v - band_gap(x)) <= 0.06 + 1e-9 for x in r.x[r.valid > 0])                     # a held gap does not fit every composition
    assert analysis.family(study, "Se_x")[0].held is None                                                 # alone, the gap follows the composition as before


def test_effects_repeat_the_curves(study):
    for key, second in (("Mu_p_cm2Vs", "Lifetime_ns"), ("Thickness_um", "Lifetime_ns"), ("Rs_ohmcm2", "T_front")):
        _, curves = analysis.conditional(study, key, second)
        for o in (*(q.key for q in TARGETS), DIRECT):
            e, M = analysis.effects(curves, o, BY_KEY[key].log), np.array([r.Y[o].mean(0) for r in curves])
            assert np.allclose(e.table.Change, M[:, -1] - M[:, 0]) and np.allclose(e.table.Span, M.max(1) - M.min(1)) and np.allclose(e.table.Percent.dropna(), (100 * (M[:, -1] / M[:, 0] - 1))[e.table.Percent.notna()])
            assert e.complete and e.apart == pytest.approx(max(np.ptp(M[i] - M[j]) for i in range(3) for j in range(i)))
            for row, r in zip(e.table.itertuples(), curves):
                assert row.Share_rising == pytest.approx((r.Y[o][:, -1] > r.Y[o][:, 0]).mean())


def test_known_physics_of_the_model(study):
    """Checked against SCAPS: mobility raises Voc at short lifetime and lowers it at long lifetime. Series resistance and transmission act on FF separately."""
    e = analysis.effects(analysis.conditional(study, "Mu_p_cm2Vs", "Lifetime_ns")[1], VOC, True)
    assert e.table.Change[0] > 0.1 and e.table.Change[2] < -0.03 and e.interaction == "clear"
    assert analysis.effects(analysis.conditional(study, "Rs_ohmcm2", "T_front")[1], "FF_pct").interaction == "none"


# --- reading of curves with a known shape ---------------------------------------------------------------------------------------------------------------

def test_parallel_curves_are_no_interaction():
    e, headline, text = read(made(lambda u: 0.6 + 0.1 * u, lambda u: 0.7 + 0.1 * u, lambda u: 0.8 + 0.1 * u))
    assert e.interaction == "none" and e.apart < 1e-12 and "independently" in headline and "No meaningful interaction" in text and "suggests" not in text


def test_growing_effect():
    e, headline, text = read(made(lambda u: 0.59 + 0.04 * u, lambda u: 0.65 + 0.12 * u, lambda u: 0.70 + 0.18 * u))
    assert e.interaction == "clear" and np.allclose(e.table.Change, [0.04, 0.12, 0.18]) and e.apart == pytest.approx(0.14)
    assert "from 0.1 to 100 cm²/V·s" in text and "+40 mV at a carrier lifetime of 0.1 ns, +120 mV at 2 ns and +180 mV at 10 ns" in text
    assert "stronger with increasing carrier lifetime" in text and "rises in every case" in text and "depends on carrier lifetime" in headline


def test_reversal_and_weak_interaction():
    _, headline, text = read(made(lambda u: 0.5 + 0.15 * u, lambda u: 0.7 + 0.001 * u, lambda u: 0.8 - 0.06 * u))
    assert "opposite directions" in headline and "rises at 0.1 ns but falls at 10 ns" in text and "At 2 ns, both ends differ by less" in text and "stronger" not in text
    e, headline, text = read(made(lambda u: 0.5 + 0.100 * u, lambda u: 0.6 + 0.108 * u, lambda u: 0.7 + 0.118 * u))
    assert e.interaction == "weak" and "at most slightly" in headline and "possible but small" in text


def test_turns_and_saturation_are_found():
    peak, valley = (lambda u: 0.7 - 0.4 * (u - 0.5) ** 2), (lambda u: 0.6 + 0.4 * (u - 0.25) ** 2)
    e, _, text = read(made(peak, valley, lambda u: 0.6 + 0.2 * (1 - np.exp(-6 * u))))
    assert e.table.Change[0] == pytest.approx(0) and e.table.Span[0] == pytest.approx(0.1)                # the ends alone would say "no effect"
    assert [[q["kind"] for q in turns] for turns in e.turns] == [["maximum"], ["minimum"], []] and e.turns[0][0]["x"] == pytest.approx(10 ** 0.5)
    assert "rises to 0.700 V at 3.16 cm²/V·s, then falls by 100 mV" in text and "falls to 0.600 V" in text and "At 10 ns, the curve levels off" in text
    wave = analysis.turning_points(np.sin(np.linspace(0, 4 * np.pi, 81)), 0.5)
    assert [k for _, k in wave] == ["maximum", "minimum", "maximum", "minimum"] and [i for i, _ in wave] == [10, 30, 50, 70]
    assert analysis.turning_points([0, 1, 0.95, 2, 3], 0.5) == [] and analysis.turning_points([3, 2, 1], 0.5) == [] and analysis.turning_points([1, 1, 1], 0.5) == []


def test_flat_curves_and_percent():
    _, headline, text = read(made(lambda u: 0.6 + 0.001 * u, lambda u: 0.7 + 0 * u, lambda u: 0.8 - 0.001 * u))
    assert "hardly reacts" in headline and "interaction" not in text and "0 mV at 2 ns" in text
    _, _, text = read(made(lambda u: 2 + 2 * u, lambda u: 8 + 4 * u, lambda u: 15 + 5 * u, output=REBUILT), REBUILT)
    assert "stronger" in text and "In percent of the starting value the order is different: 100% at 0.1 ns, 50% at 2 ns and 33% at 10 ns" in text


def test_only_the_shared_part_is_compared():
    def cut(f, low, high):
        return lambda u: np.where((u >= low) & (u <= high), f(u), np.nan)
    e, _, text = read(made(cut(lambda u: 0.5 + 0.1 * u, 0, 0.75), cut(lambda u: 0.6 + 0.1 * u, 0.25, 1), cut(lambda u: 0.7 + 0.1 * u, 0, 1)))
    assert not e.complete and np.allclose(e.table.Change, 0.05) and e.interaction == "none" and "All comparisons use" in text
    assert analysis.effects(made(cut(lambda u: u, 0, 0.4), cut(lambda u: u, 0.6, 1)), VOC) is None


# --- SHAP groups ----------------------------------------------------------------------------------------------------------------------------------------

def test_groups_hold_every_explained_candidate_once(study):
    e, t = inf.explain(study), inf.grouped(study, VOC, "Mu_p_cm2Vs", "Lifetime_ns")
    raw = e.table(VOC)
    q = raw[raw.Input == "Mu_p_cm2Vs"].SHAP.to_numpy()
    assert len(t) == 9 and t.Candidates.sum() == len(e.X) and (t.Mean * t.Candidates).sum() == pytest.approx(q.sum())
    for r in t.itertuples():
        inside = e.X.Mu_p_cm2Vs.between(r.From, r.To) & e.X.Lifetime_ns.between(r.Second_from, r.Second_to)
        assert inside.sum() == r.Candidates and (not r.Candidates or (r.Mean == pytest.approx(q[inside].mean()) and r.Median == pytest.approx(np.median(q[inside]))))
    assert inf.grouped(study, VOC, "Mu_p_cm2Vs").Candidates.sum() == len(e.X)


def test_shap_and_response_agree_in_direction(study):
    """Different quantities, but a clear average effect has to have the same sign in both."""
    for o in (q.key for q in TARGETS):
        for key in ("Lifetime_ns", "Mu_p_cm2Vs", "Back_barrier_eV"):
            change = analysis.effects(analysis.conditional(study, key)[1], o, BY_KEY[key].log).table.Change[0]
            m = inf.grouped(study, o, key).Mean
            if abs(change) > 5 * OUTPUT_BY_KEY[o].typical_error:
                assert np.sign(m[2] - m[0]) == np.sign(change), (o, key)
