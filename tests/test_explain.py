"""The explanations must show the numbers that were really used. Every result is calculated here a second time, in another way."""
import io
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import settings
from pypdf import PdfReader

from src import explain, explain_export, exporting
from src.alternatives import conservative, designs, reference_row, tolerant, trades
from src.optimisation import optimise
from src.parameters import BY_KEY, DIRECT, OUTPUT_BY_KEY, REBUILT
from src.pipeline import run_optimisation
from src.uncertainty import intervals
from src.validation import physically_plausible

FILM = {"Se_x": (0.2, 0.2, "fraction"), "Eg_eV": (1.4164, 1.4164, "eV"), "Thickness_um": (0.298, 0.298, "µm")}
STUDIES = {"all": {"seed": 3}, "other seed": {"count": 3_000, "seed": 1}, "two objectives": {"objectives": ("Voc_V", "Jsc_mAcm2")}, "direct PCE": {"objectives": (DIRECT, "FF_pct")}, "one objective": {"objectives": (REBUILT,)},
           "few": {"count": 40, "seed": 4}, "film": {"count": 2_000, **FILM}, "exploratory": {"extrapolate": True, "Lifetime_ns": (20.0, 200.0, "ns")}, "other units": {"Thickness_um": (200.0, 3000.0, "nm"), "NA_cm3": (1e20, 3e22, "m⁻³")}}


@pytest.fixture(scope="module", params=list(STUDIES))
def study(request, model):
    return run_optimisation(settings(**STUDIES[request.param]), model)


def everything(e):
    """All text of one explanation."""
    return json.dumps([e.meaning, e.useful, e.result, e.considered, e.limits, [[t, [explain_export._plain(p) for p in parts]] for t, parts in e.steps]], ensure_ascii=False, default=lambda v: v.item())


def test_every_role_has_an_explanation_of_the_selected_candidate(study):
    found = explain.strategies(study)
    for c in designs(study):
        for role, _ in c.roles:
            e = explain.explain(study, explain.key_of(role))
            assert e.row == c.row and f"{c.row + 1:,}" in e.result and e.steps[-1][0] == "Final selection" and e.meaning and e.useful and e.considered and e.limits
    assert ("pareto" in found) == ("alternatives" in found) == ("balance" in found) == (len(study.settings.objectives) > 1)
    for key in found:
        assert explain.explain(study, key) is explain.explain(study, key) and "nan" not in everything(explain.explain(study, key)).lower()


def test_population_adds_up(study):
    _, (flow, *_) = explain.population(study)
    (_, n, _, _), (_, plausible, failed, _), (_, allowed, outside, _) = flow.stages
    assert n == len(study.inputs) and plausible == physically_plausible(study.inputs, study.outputs).sum() == n - failed and allowed == study.eligible.sum() == plausible - outside


def test_balance_and_its_ranking(study):
    o = study.optimum
    if o.balanced is None:
        return
    Y = study.outputs.loc[study.eligible, o.objectives]
    shortfall = (1 - Y / Y.max()) * 100                                          # another form of the same equation
    e, t = explain.explain(study, "balance"), explain.balance_ranking(study)
    assert t.Candidate_number[0] - 1 == o.balanced and t.Pareto_optimal[0] and len(t) == len(Y)
    assert np.allclose(shortfall.loc[t.Candidate_number - 1].max(axis=1), t.Largest_shortfall_pct, atol=1e-9) and t.Largest_shortfall_pct.is_monotonic_increasing
    assert e.numbers["score_pct"] == pytest.approx(shortfall.max(axis=1).min(), abs=1e-9) and np.allclose(e.numbers["normalised_pct"], (Y / Y.max() * 100).loc[o.balanced])
    table = dict(e.steps)["Shortfall"][1]
    for row, k in zip(table.rows, o.objectives):                                 # the printed calculation gives the printed result
        assert eval(row[1].replace("×", "*").replace("−", "-")) == pytest.approx(float(row[2]), abs=0.011) == pytest.approx(shortfall[k][o.balanced], abs=0.011)


def test_highest_single_values(study):
    for k in study.optimum.objectives:
        e, Y = explain.explain(study, f"best:{k}"), study.outputs.loc[study.eligible, k]
        assert e.numbers["highest_value"] == Y.max() and e.row == Y.idxmax() and [x["value"] for x in e.numbers["ranking"]] == sorted(Y, reverse=True)[:len(e.numbers["ranking"])]
        assert e.numbers["candidates_within_typical_error"] == (Y > Y.max() - OUTPUT_BY_KEY[k].typical_error).sum() - 1


def test_most_conservative_against_all_candidates(model):
    r = run_optimisation(settings(count=600, seed=5), model)
    rows = np.flatnonzero(r.eligible)
    s, low, high = intervals(model, r.inputs.iloc[rows], r.outputs.iloc[rows])[REBUILT]
    order = np.argsort(-low)[:6]
    e = explain.explain(r, "conservative")
    assert conservative(r)[0].Row.tolist() == rows[order].tolist() and np.allclose(conservative(r)[0].Lower, low[order])           # the complete list, not only the first
    n = e.numbers
    assert e.row == rows[order[0]] and (n["lower"], n["upper"], n["standard_deviation"]) == pytest.approx((low[order[0]], high[order[0]], s[order[0]])) and n["lower"] == pytest.approx(n["prediction"] - n["factor_q"] * n["standard_deviation"])
    effect = [float(x[3]) for x in dict(e.steps)["Standard deviation of the prediction"][2].rows]
    assert np.sqrt(np.array(effect) @ np.array(model.uncertainty["error_correlation"]) @ np.array(effect)) == pytest.approx(n["standard_deviation"], abs=2e-4)


def test_most_tolerant(study):
    e, t = explain.explain(study, "tolerant"), tolerant(study)
    table, n = explain.tolerance_table(study), e.numbers
    X, Y = t.of(e.row)
    again = np.sort(study.model.predict(X.reset_index(drop=True))[t.key].to_numpy())
    place = 0.10 * (len(again) - 1)
    k = int(place)
    assert n["p10"] == pytest.approx(again[k] + (place - k) * (again[k + 1] - again[k])) == pytest.approx(table.P10.max()) and table.Candidate_number[0] - 1 == e.row
    assert (n["mean"], n["median"], n["lowest"], n["highest"]) == pytest.approx((again.mean(), np.median(again), again[0], again[-1])) and n["scenarios"] == len(X) == 32
    assert set(n["deviations"]) == set(study.settings.variable)
    for key, d in n["deviations"].items():                                       # every scenario stays inside the deviations that are shown
        slack = 1e-9 * max(1, abs(d["highest"]))
        if key != "Eg_eV":                                                       # the gap also moves with the selenium content
            assert d["lowest"] - slack <= X[key].min() and X[key].max() <= d["highest"] + slack and d["lowest"] - slack <= d["nominal"] <= d["highest"] + slack
        if not d["cut_at_edge"] and not BY_KEY[key].log and key not in ("Eg_eV", "Lifetime_ns"):
            lo, hi = study.settings.ranges()[key]
            assert d["highest"] - d["lowest"] == pytest.approx(0.2 * (hi - lo))
    for key in set(BY_KEY) - set(study.settings.variable):
        assert X[key].nunique() == 1


def test_pareto_and_alternatives(study):
    o = study.optimum
    if o.balanced is None:
        return
    Y = study.outputs.loc[study.eligible, o.objectives]
    example = [s for t, s in explain.explain(study, "pareto").steps if t == "Example of an excluded candidate"]
    if example:
        lost, winner = (int(r[0].split()[-1].replace(",", "")) - 1 for r in example[0][0].rows)
        assert lost not in o.pareto and winner in o.pareto and (Y.loc[winner] >= Y.loc[lost]).all() and (Y.loc[winner] > Y.loc[lost]).any()
    e, t = explain.explain(study, "alternatives"), explain.alternative_table(study)
    left = list(e.numbers["stages"].values())
    assert left == sorted(left, reverse=True) and left[1] == len(o.pareto) and left[-1] == len(trades(study)) and left[-2] == len(o.alternatives) == t.Chosen_in_round.notna().sum()
    gain = (Y.loc[t.Candidate_number - 1] - Y.loc[o.balanced] > [OUTPUT_BY_KEY[k].typical_error for k in o.objectives]).any(axis=1).to_numpy()
    assert (t.Gain_above_model_error == gain & t.Within_shortfall_limit & t.Not_already_a_best_design).all() and (t.Within_shortfall_limit == (t.Largest_shortfall_pct <= 25)).all()
    shortfall, shown = (1 - Y / Y.max()) * 100, [o.balanced, *o.best.values()]
    for x in e.numbers["rounds"]:                                                # distances, calculated again round by round
        d = np.linalg.norm(shortfall.loc[shown] - shortfall.loc[x["chosen"] - 1], axis=1)
        assert x["distance"] == pytest.approx(d.min()) and shown[int(d.argmin())] == x["nearest_shown"] - 1 and (x["runner_up_distance"] or 0) <= x["distance"]
        shown.append(x["chosen"] - 1)


def test_ties_are_explained(model):
    r = run_optimisation(settings(count=300, seed=6), model)
    first = int(np.flatnonzero(r.eligible)[0])
    Y = r.outputs.copy()
    Y.iloc[first] = Y.iloc[r.optimum.balanced]                                   # an earlier candidate with exactly the same predictions
    tied = replace(r, outputs=Y, cache={}, optimum=optimise(Y, r.settings.objectives, r.eligible))
    assert tied.optimum.balanced == first == explain.balance_ranking(tied).Candidate_number[0] - 1 and "2 candidates are tied" in everything(explain.explain(tied, "balance"))
    if tied.optimum.best[REBUILT] == first:
        assert "2 candidates are tied" in everything(explain.explain(tied, f"best:{REBUILT}"))


def test_missing_uncertainty_and_no_eligible_candidate(model):
    r = run_optimisation(settings(count=300, seed=6), model)
    bare = SimpleNamespace(**{k: getattr(model, k) for k in ("predict", "estimators", "source_md5", "training_points", "preprocess")}, uncertainty=None)
    other = replace(r, model=bare, cache={})
    assert "conservative" not in explain.strategies(other) and "tolerant" in explain.strategies(other) and "Most conservative" in explain.missing(other)
    assert "Most conservative" in json.loads(explain_export.selection_json(other))["not_available"]
    nothing = replace(r, plausible=np.zeros(len(r.inputs), bool), optimum=None, cache={})
    assert explain.strategies(nothing) == {} and explain.missing(nothing)


def test_files_hold_the_same_numbers(model):
    r = run_optimisation(settings(count=1_500, seed=11), model)
    data = json.loads(explain_export.selection_json(r))
    assert [x["key"] for x in data["strategies"]] == list(explain.strategies(r)) and data["settings"]["Random seed"] == "11"
    for x in data["strategies"]:
        e = explain.explain(r, x["key"])
        assert x["candidate"] == (None if e.row is None else e.row + 1) and len(x["steps"]) == len(e.steps) and x["numbers"]
    t = pd.read_csv(io.BytesIO(explain_export.ranking_csv(r, "balance")), comment="#")
    assert t.Candidate_number[0] - 1 == reference_row(r) and len(t) == r.eligible.sum()
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(explain_export.selection_pdf(r))).pages)
    assert all(f"{name}" in text for name, *_ in explain.strategies(r).values()) and f"{reference_row(r) + 1:,}" in text and "4,843" not in text
    tables, _ = exporting.study_tables(r)
    assert {"selection/balance_ranking.csv", "selection/conservative_ranking.csv", "selection/tolerance_ranking.csv", "selection/tolerance_scenarios.csv", "selection/alternative_filters.csv"} <= set(tables)
