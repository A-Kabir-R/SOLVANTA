from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.model_loader import MODEL_FILE, load_model
from src.parameters import OUTPUTS, REBUILT
from src.uncertainty import LEVELS, available, coverage, deviations, factor, highest_lower_bound, intervals

HERE = Path(__file__).parent
X = pd.read_csv(HERE / "reference_predictions.csv")


def test_same_standard_deviations_as_the_original_research_model(model):
    """reference_std.csv was written with predict(return_std=True) of the original scikit-learn model."""
    original = pd.read_csv(HERE / "reference_std.csv")
    assert np.allclose(model.deviations(X)[list(original)], original, rtol=1e-8)


def test_propagation_to_the_rebuilt_pce(model):
    """Against random draws of the three errors with the same standard deviations and correlations. The propagation is first order, so it holds where the
    errors are small compared with the values. That excludes cells that produce almost nothing."""
    Y = model.predict(X)
    S = deviations(model, X, Y)
    useful = np.flatnonzero((S / Y)[["Voc_V", "Jsc_mAcm2", "FF_pct"]].max(axis=1) < 0.2)
    assert len(useful) > 0.85 * len(X) and Y[REBUILT].drop(index=useful).max() < 1.5
    some = useful[:8]
    Y, S = Y.iloc[some], S.iloc[some]
    C = np.array(model.uncertainty["error_correlation"])
    z = np.random.default_rng(0).multivariate_normal(np.zeros(3), C, 200_000)
    for i in range(len(some)):
        v, j, f = (Y[o.key].iloc[i] + z[:, n] * S[o.key].iloc[i] for n, o in enumerate(OUTPUTS[:3]))
        assert S[REBUILT].iloc[i] == pytest.approx((v * j * f / 100).std(), rel=0.03)


def test_intervals(model):
    Y = model.predict(X)
    widths = []
    for level in LEVELS:
        b = intervals(model, X, Y, level)
        for k, (s, lo, hi) in b.items():
            assert (s > 0).all() and (lo <= Y[k]).all() and (Y[k] <= hi).all() and (lo >= 0).all()
        widths.append((b[REBUILT][2] - b[REBUILT][1]).mean())
        assert 0.8 < coverage(model, "Benchmark", REBUILT, level) / level < 1.1
    assert widths == sorted(widths) and factor(model, REBUILT, 0.95) > factor(model, REBUILT, 0.80) > 1


def test_best_lower_bound_is_exact(run):
    rows = np.flatnonzero(run.eligible)
    row, bound, checked = highest_lower_bound(run.model, run.inputs, run.outputs, REBUILT, rows)
    low = intervals(run.model, run.inputs.iloc[rows], run.outputs.iloc[rows])[REBUILT][1]
    assert row == rows[low.argmax()] and bound == pytest.approx(low.max()) and checked <= len(rows)


def test_without_the_uncertainty_file_only_the_mean_is_given(model, tmp_path):
    bare = load_model(MODEL_FILE, tmp_path / "missing.json")
    assert not available(bare) and np.allclose(bare.predict(X)[REBUILT], model.predict(X)[REBUILT])
