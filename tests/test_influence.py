"""Variance shares and Shapley values against functions with published or exact answers."""
import numpy as np
import pytest

from src import influence as inf
from src.parameters import REBUILT, TARGETS


def ishigami(U):
    """Standard test function. Exact indices for a = 7, b = 0.1: first 0.3139, 0.4424, 0; total 0.5576, 0.4424, 0.2437; pair (1, 3) 0.2437."""
    x = np.pi * (2 * U - 1)
    return (np.sin(x[:, 0]) + 7 * np.sin(x[:, 1]) ** 2 + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0]))[:, None]


def test_variance_shares_of_a_known_function():
    r = inf.variance_indices(ishigami, 3, 8192)
    assert np.allclose(r["first"][:, 0], [0.3139, 0.4424, 0], atol=0.02) and np.allclose(r["total"][:, 0], [0.5576, 0.4424, 0.2437], atol=0.02)
    for kind in ("first", "total"):
        assert (r[kind + "_low"] <= r[kind]).all() and (r[kind] <= r[kind + "_high"]).all()


def test_interactions_of_a_known_function():
    r = inf.interaction_indices(ishigami, 3, 8192)
    assert dict(zip(map(tuple, r["pairs"]), r["share"][:, 0])) == pytest.approx({(0, 1): 0, (0, 2): 0.2437, (1, 2): 0}, abs=0.02)


def test_an_input_without_effect_gets_nothing():
    r = inf.variance_indices(lambda U: U[:, :1] * 3, 2, 256)
    assert r["total"][1, 0] == 0 and r["total"][0, 0] == pytest.approx(1, abs=0.05)


def test_shapley_values_of_known_functions():
    rng = np.random.default_rng(1)
    points, background = rng.random((6, 4)), rng.random((500, 4))
    weights = np.array([3.0, -2.0, 0.5, 0.0])
    values, base, error, _ = inf.shapley(lambda U: (U @ weights)[:, None] + 7, points, background, 16)
    assert np.allclose(values.sum(1)[:, 0] + base[:, 0], points @ weights + 7)                  # the parts add up to the prediction
    assert np.allclose(values[:, 3, 0], 0) and np.allclose(np.sign(values[0, :2, 0] * weights[:2]), np.sign(points[0, :2] - 0.5))
    one = np.full((1, 2), 1.0)
    values, *_ = inf.shapley(lambda U: (U[:, 0] * U[:, 1])[:, None], one, np.zeros((10, 2)), 8)
    assert np.allclose(values[0, :, 0], 0.5)                                                    # a pure interaction is shared equally


def test_explanations_of_a_study(run):
    e = inf.explain(run)
    assert "Rs_ohmcm2" not in e.inputs and len(e.X) == inf.EXPLAINED
    assert np.allclose(e.values.sum(1) + e.base, e.prediction) and np.allclose(e.prediction, run.model.predict(e.X)[[o.key for o in TARGETS]])
    t = e.importance(REBUILT)
    assert t.iloc[:, 1].is_monotonic_decreasing and t.Input[0] in ("Lifetime_ns", "Mu_p_cm2Vs")
    assert e.table(REBUILT).Position.between(0, 1).all()
    assert inf.explain(run) is e
