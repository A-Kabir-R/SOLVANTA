import numpy as np
import pandas as pd
import pytest
from conftest import settings

from src.parameters import BY_KEY, GAP, GAP_MARGIN, PARAMETERS, band_gap
from src.pipeline import SettingsError, run_optimisation
from src.sampling import sobol_candidates
from src.validation import EXPLORATORY, IN_DOMAIN, UNSUPPORTED, beyond_training, check_range, classify, domain_reasons, gap_against_composition, trained_gaps

FULL = {p.key: (p.low, p.high) for p in PARAMETERS}


@pytest.mark.parametrize("count", [1_000, 1_024, 5_000, 12_345, 100_000])
def test_exact_count_no_duplicates_inside_ranges(count):
    s = sobol_candidates(FULL, count, 1)
    assert len(s.table) == count and not s.table.duplicated().any() and list(s.table) == list(FULL)
    for k, (lo, hi) in FULL.items():
        assert s.table[k].between(lo, hi).all()
    assert (classify(s.table) == IN_DOMAIN).all()


def test_seed_repeats_and_changes_the_candidates():
    a, b, c = (sobol_candidates(FULL, 1_500, seed).table for seed in (5, 5, 6))
    assert a.equals(b) and not a.equals(c)


def test_a_smaller_run_is_the_start_of_a_larger_one():
    assert sobol_candidates(FULL, 1_000, 5).table.equals(sobol_candidates(FULL, 3_000, 5).table.iloc[:1_000])


def test_even_coverage_on_the_learned_scale():
    t = sobol_candidates(FULL, 4_096, 3).table
    for p in PARAMETERS:
        v, lo, hi = (np.log10(q) if p.log else q for q in (t[p.key], p.low, p.high))
        if p.key == GAP:                    # sampled evenly around the gap of the composition
            v, lo, hi = t[GAP] - band_gap(t.Se_x), -GAP_MARGIN, GAP_MARGIN
        assert np.histogram((v - lo) / (hi - lo), 8, (0, 1))[0] == pytest.approx(512, abs=1)


def test_band_gap_fits_the_composition():
    t = sobol_candidates(FULL | {GAP: (1.42, 1.45)}, 2_000, 1).table
    assert t[GAP].between(1.42, 1.45).all() and (classify(t) == IN_DOMAIN).all()
    fixed = sobol_candidates(FULL | {"Se_x": (0.237, 0.237), GAP: (1.42, 1.42)}, 1_000, 1).table
    assert (fixed[GAP] == 1.42).all() and (classify(fixed) == IN_DOMAIN).all()
    assert np.allclose(band_gap(np.array([0.237, 0.167, 0.195])), [1.410, 1.424, 1.417], atol=6e-4)      # the three films of the research project


def test_band_gap_that_does_not_fit_is_kept_and_marked():
    assert gap_against_composition((0.09, 0.36), (1.34, 1.51)) is None and gap_against_composition((0.24, 0.24), (1.35, 1.36)) is None
    assert "part of your selenium range" in gap_against_composition((0.09, 0.36), (1.48, 1.48))
    assert "your selenium content" in gap_against_composition((0.3, 0.36), (1.50, 1.51))
    t = sobol_candidates(FULL | {GAP: (1.48, 1.48)}, 2_000, 1).table
    fits = (1.48 - band_gap(t.Se_x)).abs() <= GAP_MARGIN
    assert (t[GAP] == 1.48).all() and 0 < fits.sum() < 2_000 and ((classify(t) == fits) == IN_DOMAIN).all()
    wide = sobol_candidates(FULL | {GAP: (1.2, 1.7)}, 2_000, 1).table                                     # beyond on purpose: the whole range is used
    assert wide[GAP].min() < 1.21 and wide[GAP].max() > 1.69 and not (classify(wide) == IN_DOMAIN).all()
    assert trained_gaps(0.09, 0.36) == pytest.approx((1.3416, 1.5056), abs=1e-4)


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
    (GAP, 0.05, 1.4, "below the physical"), (GAP, 1.4, 14, "above the physical"), ("Se_x", 0.1, 1.2, "above the physical"), ("T_front", 0.8, 1.1, "above the physical"), ("Lifetime_ns", None, 1, "Enter both"),
    ("S_interface_cms", 1e2, 1e8, "above the physical"), ("NA_cm3", float("nan"), 1e15, "ordinary numbers")])
def test_impossible_ranges(key, lo, hi, text):
    assert text in check_range(key, lo, hi)


def test_extrapolation_warnings():
    assert all(beyond_training(k, *v) is None and check_range(k, *v) is None for k, v in FULL.items())
    assert "70 mV" in beyond_training("NA_cm3", 1e15, 1e17) and "never recommended" in beyond_training("NA_cm3", 1e15, 1e17) and "never tested" in beyond_training("NA_cm3", 1e15, 1e18)
    assert "never tested" in beyond_training("Se_x", 0.05, 0.3)


def test_run_refuses_bad_settings(model):
    for bad in (settings(objectives=()), settings(Thickness_um=(3.0, 1.0, "µm")), settings(count=0), settings(objectives=("Eta",))):
        with pytest.raises(SettingsError):
            run_optimisation(bad, model)


def test_doping_beyond_its_range_is_never_recommended(model):
    wide = dict(NA_cm3=(1e14, 1e17, "cm⁻³"))
    strict, open_ = (run_optimisation(settings(count=1_000, extrapolate=e, **wide), model) for e in (False, True))
    for r in (strict, open_):
        assert 0 < r.inside.sum() < 1_000 and "NA_cm3" in r.settings.warnings() and all(r.inputs.NA_cm3[row] <= 3e16 for _, row in r.recommended())
        assert not (r.eligible & (r.inputs.NA_cm3 > 3.0001e16)).any()
    outside_only = run_optimisation(settings(count=1_000, extrapolate=True, NA_cm3=(5e16, 1e17, "cm⁻³")), model)
    assert outside_only.optimum is None and outside_only.recommended() == []


def test_tested_extrapolation_needs_permission(model):
    strict, open_ = (run_optimisation(settings(count=1_000, extrapolate=e, Lifetime_ns=(1.0, 200.0, "ns")), model) for e in (False, True))
    assert all(strict.inside[r] for _, r in strict.recommended()) and open_.eligible.sum() > strict.eligible.sum() == (strict.inside & strict.plausible).sum()
    gap = run_optimisation(settings(count=1_000, Eg_eV=(1480.0, 1480.0, "meV")), model)
    assert list(gap.settings.warnings()) == [GAP] and 0 < gap.inside.sum() < 1_000 and all(gap.inside[r] for _, r in gap.recommended())


def test_three_prediction_domains():
    x = {p.key: (p.low * p.high) ** 0.5 if p.log else (p.low + p.high) / 2 for p in PARAMETERS}
    x[GAP] = float(band_gap(x["Se_x"]))
    domain = lambda **c: int(classify(pd.DataFrame([x | c]))[0])
    assert domain() == IN_DOMAIN and domain(**{p.key: p.high for p in PARAMETERS if p.key not in ("Se_x", GAP)}) == IN_DOMAIN          # limits belong to the range
    assert domain(Thickness_um=3.9) == domain(Lifetime_ns=150) == EXPLORATORY
    for c in (dict(Thickness_um=4.1), dict(Lifetime_ns=201), dict(NA_cm3=3.1e16), dict(Thickness_um=3.9, Lifetime_ns=150), dict(Thickness_um=0.1), dict(Mu_p_cm2Vs=150),
              dict(T_front=0.99), {GAP: x[GAP] + 0.07}, dict(Se_x=0.5)):
        assert domain(**c) == UNSUPPORTED, c
    assert domain_reasons(x) == [] and "Acceptor doping" in domain_reasons(x | {"NA_cm3": 1e17})[0] and "Band gap" in domain_reasons(x | {GAP: 1.6})[0]


def test_labels_match_the_model():
    assert {k for k, p in BY_KEY.items() if p.log} == {"Thickness_um", "Lifetime_ns", "NA_cm3", "Mu_p_cm2Vs", "Mu_ratio", "S_interface_cms"}
