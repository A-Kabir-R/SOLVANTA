import numpy as np
import pytest
from conftest import settings

from src.parameters import BY_KEY, PARAMETERS
from src.pipeline import SettingsError, run_optimisation
from src.sampling import sobol_candidates
from src.validation import beyond_training, check_range, inside_training

FULL = {p.key: (p.low, p.high) for p in PARAMETERS}


@pytest.mark.parametrize("count", [1_000, 1_024, 5_000, 12_345, 100_000])
def test_exact_count_no_duplicates_inside_ranges(count):
    s = sobol_candidates(FULL, count, 1)
    assert len(s.table) == count and not s.table.duplicated().any() and list(s.table) == list(FULL)
    for k, (lo, hi) in FULL.items():
        assert s.table[k].between(lo, hi).all()
    assert inside_training(s.table).all()


def test_seed_repeats_and_changes_the_candidates():
    a, b, c = (sobol_candidates(FULL, 1_500, seed).table for seed in (5, 5, 6))
    assert a.equals(b) and not a.equals(c)


def test_a_smaller_run_is_the_start_of_a_larger_one():
    assert sobol_candidates(FULL, 1_000, 5).table.equals(sobol_candidates(FULL, 3_000, 5).table.iloc[:1_000])


def test_even_coverage_on_the_learned_scale():
    t = sobol_candidates(FULL, 4_096, 3).table
    for p in PARAMETERS:
        v, lo, hi = (np.log10(q) if p.log else q for q in (t[p.key], p.low, p.high))
        assert np.histogram((v - lo) / (hi - lo), 8, (0, 1))[0] == pytest.approx(512, abs=1)


def test_fixed_inputs():
    t = sobol_candidates(FULL | {"Thickness_um": (0.57, 0.57)}, 1_000, 1).table
    assert (t.Thickness_um == 0.57).all() and not t.duplicated().any()
    with pytest.raises(ValueError, match="one combination"):
        sobol_candidates({k: (v[0], v[0]) for k, v in FULL.items()}, 1_000, 1)


def test_duplicates_are_replaced_or_reported():
    two = {k: (v[0], v[0]) for k, v in FULL.items()} | {"T_front": (0.8, np.nextafter(0.8, 1))}       # only two values possible
    with pytest.raises(ValueError, match="only 2 different"):
        sobol_candidates(two, 1_000, 1)
    s = sobol_candidates(two, 2, 1)
    assert len(s.table) == 2


@pytest.mark.parametrize("key, lo, hi, text", [
    ("Thickness_um", 0, 1, "greater than zero"), ("Thickness_um", 2, 1, "larger than the maximum"), ("Se_x", -0.1, 0.2, "below the physical"),
    ("Se_x", 0.1, 1.2, "above the physical"), ("T_front", 0.8, 1.1, "above the physical"), ("Lifetime_ns", None, 1, "Enter both"),
    ("S_interface_cms", 1e2, 1e8, "above the physical"), ("NA_cm3", float("nan"), 1e15, "ordinary numbers")])
def test_impossible_ranges(key, lo, hi, text):
    assert text in check_range(key, lo, hi)


def test_extrapolation_warnings():
    assert all(beyond_training(k, *v) is None and check_range(k, *v) is None for k, v in FULL.items())
    assert "1.21" in beyond_training("NA_cm3", 1e15, 1e17) and "never tested" in beyond_training("NA_cm3", 1e15, 1e18)
    assert "never tested" in beyond_training("Se_x", 0.05, 0.3)


def test_run_refuses_bad_settings(model):
    for bad in (settings(objectives=()), settings(Thickness_um=(3.0, 1.0, "µm")), settings(count=0), settings(objectives=("Eta",))):
        with pytest.raises(SettingsError):
            run_optimisation(bad, model)


def test_candidates_outside_the_trained_ranges_need_permission(model):
    wide = dict(NA_cm3=(1e14, 1e17, "cm⁻³"))
    strict, open_ = (run_optimisation(settings(count=1_000, extrapolate=e, **wide), model) for e in (False, True))
    assert 0 < strict.inside.sum() < 1_000 and "NA_cm3" in strict.settings.warnings()
    assert all(strict.inside[r] for _, r in strict.recommended())
    assert open_.eligible.sum() == open_.plausible.sum() > strict.eligible.sum()
    outside_only = run_optimisation(settings(count=1_000, NA_cm3=(5e16, 1e17, "cm⁻³")), model)
    assert outside_only.optimum is None and outside_only.recommended() == []


def test_labels_match_the_model():
    assert {k for k, p in BY_KEY.items() if p.log} == {"Thickness_um", "Lifetime_ns", "NA_cm3", "Mu_p_cm2Vs", "Mu_ratio", "S_interface_cms"}
