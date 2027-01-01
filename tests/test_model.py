from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.model_loader import load_model
from src.parameters import OUTPUTS, REBUILT, band_gap

REFERENCE = pd.read_csv(Path(__file__).parent / "reference_predictions.csv")
OUT = [o.key for o in OUTPUTS]


def rounding(model, X):
    """Largest difference that rounding alone explains, for each output. A prediction is the sum of 2,041 terms of both signs whose absolute values add up
    to much more than the result (1.9 million for FF). The order of the additions depends on the block size and the processor, and each order is exact
    only to about the machine precision times this sum. Factor 10: safety margin, still below 0.00001 of every printed digit."""
    Z = model.preprocess(X)
    return np.array([10 * np.finfo(float).eps * e.scale * np.abs(e._correlation(Z) * e.weights).sum(1).max() for e in model.estimators.values()])


def test_four_estimators_and_twelve_inputs_in_training_order(model):
    assert list(model.estimators) == ["Voc_V", "Jsc_mAcm2", "FF_pct", "PCE_pct"]
    assert model.inputs == ["Thickness_um", "Lifetime_ns", "NA_cm3", "Mu_p_cm2Vs", "Mu_ratio", "S_interface_cms", "Se_x", "CBO_eV",
                            "Back_barrier_eV", "Rs_ohmcm2", "T_front", "dEg_total_eV"]
    assert [e.nu for e in model.estimators.values()] == [2.5, 2.5, 1.5, 2.5]


def test_same_predictions_as_the_original_research_model(model):
    """reference_predictions.csv was written by tools/export_model.py with the original scikit-learn model."""
    difference = np.abs(model.predict(REFERENCE)[OUT] - REFERENCE[OUT]).max()
    assert (difference < 1e-9).all(), difference


def test_column_order_does_not_matter_and_missing_columns_do(model):
    a = model.predict(REFERENCE)
    assert a.equals(model.predict(REFERENCE[sorted(model.inputs)]))
    with pytest.raises(ValueError, match="NA_cm3"):
        model.predict(REFERENCE.drop(columns="NA_cm3"))


def test_the_band_gap_is_converted_for_the_model(model):
    entered = REFERENCE.assign(Eg_eV=band_gap(REFERENCE.Se_x) + REFERENCE.dEg_total_eV).drop(columns="dEg_total_eV")
    assert np.allclose(model.predict(entered), model.predict(REFERENCE), rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="Eg_eV"):
        model.predict(entered.drop(columns="Eg_eV"))


def test_blocks_give_the_same_result_as_single_rows(model):
    part = REFERENCE.iloc[:140]
    limit = rounding(model, part)
    assert (limit < [1e-9, 1e-9, 1e-8, 1e-9]).all()                          # the limit itself has to stay far below anything that is shown
    for size in (1, 7, 64):
        blocks = pd.concat([model.predict(part.iloc[i:i + size]) for i in range(0, len(part), size)])
        assert (np.abs(model.predict(part)[OUT] - blocks[OUT]).max() <= limit).all()


def test_progress_reaches_the_total(model):
    seen = []
    model.predict(REFERENCE, lambda done, total: seen.append((done, total)))
    assert seen[-1] == (300, 300) and seen == sorted(seen)


def test_recalculated_pce_is_separate_from_the_direct_one(model):
    Y = model.predict(REFERENCE)
    assert np.allclose(Y[REBUILT], Y.Voc_V * Y.Jsc_mAcm2 * Y.FF_pct / 100)
    assert not np.allclose(Y[REBUILT], Y.PCE_pct)


def test_missing_model_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        load_model(tmp_path / "nothing.npz")
