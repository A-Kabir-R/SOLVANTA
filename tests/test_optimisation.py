import itertools

import numpy as np
import pandas as pd
import pytest
from conftest import ALL, settings

from src.optimisation import COMMON_WITHIN, optimise, pareto_rows
from src.parameters import DIRECT, OUTPUT_BY_KEY, OUTPUTS, REBUILT
from src.pipeline import run_optimisation


def brute_force(V):
    return [i for i in range(len(V)) if not ((V >= V[i]).all(1) & (V > V[i]).any(1)).any()]


@pytest.mark.parametrize("columns", [1, 2, 3, 4])
def test_pareto_set_against_brute_force(columns):
    rng = np.random.default_rng(columns)
    for V in (rng.normal(size=(600, columns)), rng.integers(0, 5, (400, columns)).astype(float)):       # the second one has many ties
        assert pareto_rows(V).tolist() == brute_force(V)


def test_small_example_with_known_answer():
    Y = pd.DataFrame({"Voc_V": [1.0, 0.95, 0.5, 0.9], "Jsc_mAcm2": [10.0, 28.5, 30.0, 20.0]})
    o = optimise(Y, ["Voc_V", "Jsc_mAcm2"], np.ones(4, bool))
    assert o.best == {"Voc_V": 0, "Jsc_mAcm2": 2} and o.balanced == 1 and o.pareto.tolist() == [0, 1, 2]
    assert o.common_exists and o.common_count == 1 and max(o.shortfall.values()) == pytest.approx(5)
    o = optimise(Y, ["Voc_V", "Jsc_mAcm2"], np.array([True, False, True, True]))
    assert not o.common_exists and o.balanced == 3


def test_every_combination_of_objectives(run):
    for n in range(1, 5):
        for chosen in itertools.combinations(ALL, n):
            o = optimise(run.outputs, list(chosen), run.eligible)
            Y = run.outputs[run.eligible]
            for k in chosen:
                assert run.outputs[k].iloc[o.best[k]] == Y[k].max()
            if n == 1:
                assert o.balanced is None and not len(o.pareto)
                continue
            assert o.balanced in o.pareto and set(o.alternatives) <= set(o.pareto) and run.eligible[o.pareto].all()
            short = (Y[list(chosen)].max() - Y[list(chosen)]) / Y[list(chosen)].max() * 100
            assert max(o.shortfall.values()) == pytest.approx(short.max(axis=1).min())
            assert o.common_exists == bool((short.max(axis=1) <= COMMON_WITHIN).any())
            for r in o.alternatives:            # a listed alternative gains more than the model error somewhere
                assert any(run.outputs[k].iloc[r] - run.outputs[k].iloc[o.balanced] > OUTPUT_BY_KEY[k].typical_error for k in chosen)


def test_no_objective_and_no_candidate(run):
    with pytest.raises(ValueError, match="objective"):
        optimise(run.outputs, [], run.eligible)
    with pytest.raises(ValueError, match="No candidate"):
        optimise(run.outputs, ["PCE_pct"], np.zeros(len(run.outputs), bool))


def test_same_settings_give_the_same_result(model):
    a, b = (run_optimisation(settings(count=1_000), model) for _ in range(2))
    assert a.outputs.equals(b.outputs) and a.recommended() == b.recommended()


def test_all_outputs_are_kept_for_one_objective(model):
    r = run_optimisation(settings(count=1_000, objectives=("FF_pct",)), model)
    assert list(r.outputs) == [o.key for o in OUTPUTS] + [REBUILT] and r.recommended()[0][0].startswith("Best FF") and len(ALL) == 4


def test_rebuilt_pce_decides_unless_the_direct_one_is_chosen(model):
    rebuilt, direct = (run_optimisation(settings(count=3_000, objectives=("Voc_V", k)), model) for k in (REBUILT, DIRECT))
    assert rebuilt.settings.efficiency == REBUILT and direct.settings.efficiency == DIRECT
    for r, k in ((rebuilt, REBUILT), (direct, DIRECT)):
        Y = r.outputs[r.eligible]
        assert r.optimum.best[k] == Y[k].idxmax()
        assert sorted(r.optimum.pareto) == sorted(Y.index[brute_force(Y[["Voc_V", k]].to_numpy())])
