"""The analyses against functions whose answer is known, and against a direct calculation with the real model."""
import numpy as np
import pandas as pd
import pytest
from conftest import settings

from src import analysis
from src.parameters import BY_KEY, DIRECT, GAP, GAP_MARGIN, PARAMETERS, REBUILT, TARGETS, band_gap, rebuilt_pce
from src.pipeline import run_optimisation

VOC, JSC, FF = (o.key for o in TARGETS[:3])


class Known:
    """A stand-in model with simple formulas instead of the Gaussian processes."""
    source_md5, uncertainty = "known", None

    def __init__(self, jsc=lambda X: 20 + 0 * X.Se_x):
        self.jsc, self.calls = jsc, 0

    def predict(self, X, progress=None):
        self.calls += 1
        Y = pd.DataFrame({VOC: 0.8 + 0.05 * np.log10(X.Lifetime_ns), JSC: self.jsc(X), FF: 60 + 20 * X.T_front + 2 * np.log10(X.Mu_p_cm2Vs)}, index=X.index)
        Y[DIRECT] = Y[REBUILT] = rebuilt_pce(Y[VOC], Y[JSC], Y[FF])
        return Y


def study(model=None, **changes):
    fixed = {p.key: (p.low, p.low, p.unit) for p in PARAMETERS} | {"Se_x": (0.2, 0.2, "fraction"), GAP: (1.41, 1.41, "eV"), "Lifetime_ns": (1.0, 1.0, "ns")}
    return run_optimisation(settings(count=300, **(fixed | changes)), model or Known())


def test_partial_dependence_is_the_average_of_changed_candidates(run, model):
    for key in ("Lifetime_ns", "Se_x", "Thickness_um"):
        r = analysis.response(run, key)
        assert np.allclose([r.x[0], r.x[-1]], run.settings.ranges()[key]) and len(r.x) == analysis.CURVE_POINTS
        steps = np.diff(np.log10(r.x) if BY_KEY[key].log else r.x)
        assert np.allclose(steps, steps[0])                                                     # even steps on the scale of the input
        g = 17
        X = r.base.copy()
        X[key] = r.x[g]
        if key == "Se_x":                                                                      # the gap follows the composition and stays allowed
            X[GAP] = analysis.space_of(run).replace(r.base, key, r.x[g])[GAP]
            assert ((X[GAP] - band_gap(X.Se_x)).abs() <= GAP_MARGIN + 1e-9).all()
        Y = model.predict(X)
        for o in TARGETS:
            assert r.table(o.key).Mean[g] == pytest.approx(Y[o.key].mean(), rel=1e-9)
            assert np.allclose(r.Y[o.key][:, g], Y[o.key])                                      # single curves (ICE) come from the same predictions
        product = rebuilt_pce(*(r.table(k).Mean[g] for k in (VOC, JSC, FF)))
        assert abs(product - r.table(REBUILT).Mean[g]) > 1e-3                                   # PCE was averaged, not calculated from averages


def test_only_the_chosen_input_changes():
    r = study(Lifetime_ns=(0.1, 10.0, "ns"), T_front=(0.8, 0.9, "fraction"))
    c = analysis.response(r, "Lifetime_ns")
    assert np.allclose(c.Y[VOC], 0.8 + 0.05 * np.log10(c.x)) and np.allclose(c.Y[FF], c.Y[FF][:, :1])
    assert set(r.settings.variable) == {"Lifetime_ns", "T_front"}
    with pytest.raises(KeyError):
        analysis.response(r, "no input")


def test_scenarios_use_the_same_configurations_and_equal_slices_of_the_map():
    r = study(Known(lambda X: 20 + 3 * np.log10(X.Lifetime_ns) * np.log10(X.Mu_p_cm2Vs)), Lifetime_ns=(0.1, 10.0, "ns"), Mu_p_cm2Vs=(0.1, 10.0, "cm²/V·s"), T_front=(0.8, 0.9, "fraction"))
    levels = analysis.levels(r, "Mu_p_cm2Vs", 3)
    assert np.allclose(np.log10(levels), [-0.8, 0, 0.8])
    curves = analysis.family(r, "Lifetime_ns", None, "Mu_p_cm2Vs", levels)
    assert all(c.base[["T_front"]].equals(curves[0].base[["T_front"]]) and np.allclose(c.base.Mu_p_cm2Vs, v) for c, v in zip(curves, levels))
    for c, v in zip(curves, levels):
        assert np.allclose(c.table(JSC).Mean, 20 + 3 * np.log10(c.x) * np.log10(v))
    s = analysis.surface(r, ("Lifetime_ns", "Mu_p_cm2Vs"), analysis.references(r, 1), points=5)
    middle = analysis.family(r, "Lifetime_ns", analysis.references(r, 1), "Mu_p_cm2Vs", (s.x2[2],), points=5)[0]
    assert np.allclose(s.Z[JSC][2], middle.Y[JSC][0])


def test_maps_and_the_share_of_joint_effects():
    r = study(Known(lambda X: 20 + np.log10(X.Lifetime_ns) + np.log10(X.Mu_p_cm2Vs)), Lifetime_ns=(0.1, 10.0, "ns"), Mu_p_cm2Vs=(0.1, 10.0, "cm²/V·s"))
    s = analysis.surface(r, ("Lifetime_ns", "Mu_p_cm2Vs"))
    assert s.Z[JSC].shape == (analysis.MAP_POINTS,) * 2 and s.joint_share(JSC) == pytest.approx(0, abs=1e-12)
    assert s.best(JSC) == (20, 20) and s.Z[JSC][0, 20] == pytest.approx(20) and s.Z[JSC][20, 0] == pytest.approx(20)
    r = study(Known(lambda X: 20 + np.log10(X.Lifetime_ns) * np.log10(X.Mu_p_cm2Vs)), Lifetime_ns=(0.1, 10.0, "ns"), Mu_p_cm2Vs=(0.1, 10.0, "cm²/V·s"))
    assert analysis.surface(r, ("Lifetime_ns", "Mu_p_cm2Vs")).joint_share(JSC) == pytest.approx(1)
    assert len(analysis.pairs(r)) == 1


def test_all_pairs_are_offered(run):
    pairs = analysis.pairs(run)
    k = len(run.settings.variable)
    assert len(pairs) == len({frozenset(q) for q in pairs}) == k * (k - 1) // 2 and pairs[0] == ("Thickness_um", "Lifetime_ns")


def test_poor_cells_do_not_disappear_from_an_average_where_they_are_poor():
    """Half of the candidates lose their current at short lifetime. Averaging only what is left would show a better cell there."""
    jsc = lambda X: np.where(X.T_front < 0.83, np.maximum(0, 10 * np.log10(X.Lifetime_ns) + 5), 20 + 5 * np.log10(X.Lifetime_ns))
    r = study(Known(jsc), Lifetime_ns=(0.1, 10.0, "ns"), T_front=(0.8, 0.9, "fraction"))
    c = analysis.response(r, "Lifetime_ns")
    assert c.left_out and len(set(c.valid)) == 1 and not c.population_changes
    assert (np.diff(c.table(JSC).Mean) > 0).all() and np.allclose(c.table(JSC).Mean, 20 + 5 * np.log10(c.x))


def test_changing_populations_do_not_bend_the_curve():
    x = np.linspace(0, 1, 11)
    level = np.array([0.0, 10.0, 20.0, 30.0])[:, None]
    y = level + 2 * x
    full = analysis.accumulated(y)
    assert np.allclose(full, 15 + 2 * x)
    for i, (a, b) in enumerate(((0, 5), (2, 8), (4, 11), (6, 11))):                             # every configuration is valid on its own part only
        y[i, :a] = y[i, b:] = np.nan
    assert np.ptp(np.nanmean(y, 0) - 2 * x) > 20                                                # a plain average jumps
    assert np.ptp(analysis.accumulated(y) - 2 * x) < 1e-12                                      # the accumulated one keeps the true slope
    y[:, 9:] = np.nan
    assert np.isnan(analysis.accumulated(y)[9:]).all()


def test_band_gap_curve_has_no_jump(run):
    t = analysis.response(run, GAP).table(JSC)
    assert np.abs(np.diff(t.Mean.dropna())).max() < 0.5 and t.Valid.min() < t.Valid.max()


def test_unsupported_points_stay_empty(model):
    r = run_optimisation(settings(count=500, NA_cm3=(1e15, 1e17, "cm⁻³")), model)
    c = analysis.response(r, "NA_cm3")
    beyond = c.x > 3.0001e16
    assert beyond.any() and c.table(REBUILT).Mean[beyond].isna().all() and c.table(REBUILT).Mean[~beyond].notna().all()
    s = analysis.surface(r, ("NA_cm3", "Lifetime_ns"))
    assert np.isnan(s.Z[REBUILT][:, s.x1 > 3.0001e16]).all() and s.x1[s.best(REBUILT)[1]] <= 3.0001e16
    assert analysis.supported_space(r).ranges["NA_cm3"][1] == pytest.approx(3e16) and analysis.narrowed(r) == ["NA_cm3"]


def test_optimum():
    x = np.linspace(0, 10, 101)
    b = analysis.optimum(x, 20 - (x - 4) ** 2)
    assert b["x"] == 4 and b["value"] == 20 and not b["at_edge"] and b["low"] == pytest.approx(3.6) and b["high"] == pytest.approx(4.4) and not b["broad"]
    assert analysis.optimum(x, x)["at_edge"] and analysis.optimum(x, np.full(101, 5.0))["broad"] and analysis.optimum(x, np.full(101, np.nan)) is None


def test_crossings():
    x = np.linspace(0, 10, 41)
    one = analysis.crossings(x, x, np.full(41, 3.1))
    assert len(one) == 1 and one[0]["x"] == pytest.approx(3.1) and one[0]["before"] == "b" and one[0]["clear"]
    several = analysis.crossings(x, np.cos(x), np.zeros(41))
    assert np.allclose([c["x"] for c in several], np.pi * np.array([0.5, 1.5, 2.5]), atol=0.02) and [c["before"] for c in several] == ["a", "b", "a"]
    assert analysis.crossings(x, x + 1, x) == [] and analysis.crossings(x, x, x) == []          # never, and equal everywhere
    assert analysis.crossings(x, (x - 5) ** 2, np.zeros(41)) == []                              # touching is not crossing
    assert not analysis.crossings(x, 0.01 * (x - 5.1), np.zeros(41), tolerance=0.23)[0]["clear"]
    g = np.geomspace(0.1, 100, 31)
    assert analysis.crossings(g, np.log10(g), np.full(31, 0.33), log=True)[0]["x"] == pytest.approx(10 ** 0.33)
    gap = np.where((x > 4) & (x < 6), np.nan, x - 5.05)
    assert len(analysis.crossings(x, gap, np.zeros(41))) == 1                                   # also across missing points


@pytest.mark.parametrize("y, kind", [(lambda u: 5 * u, "rising"), (lambda u: -5 * u, "falling"), (lambda u: 0 * u, "flat"), (lambda u: 5 - 20 * (u - 0.5) ** 2, "peak"), (lambda u: 20 * (u - 0.5) ** 2, "valley")])
def test_shape_of_a_curve(y, kind):
    u = np.linspace(0, 1, 41)
    assert analysis.shape(u, y(u), REBUILT)["kind"] == kind
    assert analysis.shape(u, np.full(41, np.nan), REBUILT)["kind"] == "unknown"


def test_saturation_is_recognised():
    u = np.linspace(0, 1, 41)
    assert analysis.shape(u, 10 * (1 - np.exp(-8 * u)), REBUILT)["levels_off"] and not analysis.shape(u, 10 * u, REBUILT)["levels_off"]


def test_decomposition_of_a_pce_difference():
    a, b = {VOC: 0.8, JSC: 20.0, FF: 60.0}, {VOC: 0.84, JSC: 25.0, FF: 57.0}
    d = analysis.decomposition(a, b)
    pa, pb = (rebuilt_pce(*v.values()) for v in (a, b))
    assert d["total"] == pytest.approx(100 * np.log(pb / pa)) == pytest.approx(sum(d["parts"].values()))
    assert d["points"] == pytest.approx(pb - pa) and d["percent"] == pytest.approx(100 * (pb / pa - 1)) and d["parts"][FF] < 0 < d["parts"][JSC]
    back = analysis.decomposition(b, a)
    assert back["total"] == pytest.approx(-d["total"]) and analysis.decomposition(a, b | {JSC: 0.0}) is None


def test_statistics_and_correlations(run):
    Y = run.outputs[run.eligible]
    s = analysis.statistics(run)
    assert s.loc[REBUILT, "Median"] == pytest.approx(Y[REBUILT].median()) and s.loc[VOC, "P95"] == pytest.approx(np.percentile(Y[VOC], 95)) and s.loc[FF, "Standard deviation"] == pytest.approx(Y[FF].std())
    for method in ("spearman", "pearson"):
        m, n = analysis.correlations(run, method)
        assert n == run.eligible.sum() and "Rs_ohmcm2" not in m and DIRECT not in m                # the fixed input is left out
        life = np.log10(run.inputs.Lifetime_ns[run.eligible])
        assert m.loc["Lifetime_ns", VOC] == pytest.approx(life.corr(Y[VOC], method)) and np.allclose(m, m.T)


def test_results_are_kept_with_their_study():
    m = Known()
    r = study(m, Lifetime_ns=(0.1, 10.0, "ns"), T_front=(0.8, 0.9, "fraction"))
    first, calls = analysis.response(r, "Lifetime_ns"), m.calls
    assert analysis.response(r, "Lifetime_ns") is first and m.calls == calls                    # looking again costs nothing
    other = study(m, Lifetime_ns=(0.1, 20.0, "ns"), T_front=(0.8, 0.9, "fraction"))
    assert not other.cache and other.id != r.id and analysis.response(other, "Lifetime_ns").x[-1] == 20     # a new study starts empty and uses its own range
    assert study(m, Lifetime_ns=(0.1, 10.0, "ns"), T_front=(0.8, 0.9, "fraction")).id == r.id
