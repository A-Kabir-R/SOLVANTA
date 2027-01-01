"""The three CdSeTe films of the research project under equal assumed electrical conditions.

Measured: selenium content (EDS), thickness and optical band gap. Never measured: lifetime, doping, mobility, band offset, interface and contact."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .analysis import COLUMNS, Response, Unavailable, references, respond, same_population
from .parameters import GAP, GAP_MARGIN, PARAMETERS, band_gap
from .physics import CHI_ZNO_REFERENCE, affinity
from .validation import classify, physically_plausible

MEASURED = ("Se_x", "Thickness_um")
ELECTRICAL = tuple(p.key for p in PARAMETERS if p.key not in (*MEASURED, GAP))
SWEEPS = ("Lifetime_ns", "NA_cm3", "Mu_p_cm2Vs", "Back_barrier_eV", "S_interface_cms", "CBO_eV", "Mu_ratio", "Rs_ohmcm2", "T_front")


@dataclass(frozen=True)
class Film:
    name: str
    se: float
    thickness_um: float
    optical_gap: float
    note: str


FILMS = (Film("C-103", 0.24, 0.570, 1.42, "The project report gives this composition in two ways."),
         Film("C-104", 0.17, 0.390, 1.48, "The thickness is provisional: the project report prints both 390 and 290 nm."),
         Film("C-105", 0.20, 0.298, 1.46, "The project report swaps the optical band gaps of C-104 and C-105 between two tables."))
BY_NAME = {f.name: f for f in FILMS}


def gap_of(film, reported=False):
    """Band gap for the model: from the composition, as in the SCAPS models of the films, or the reported optical gap if the model supports it."""
    calculated = float(band_gap(film.se))
    if not reported:
        return calculated
    if abs(film.optical_gap - calculated) > GAP_MARGIN + 1e-9:
        raise Unavailable(f"The reported band gap of {film.name} is too far from its composition for the model.")
    return film.optical_gap


def preset(film, conditions, reported=False):
    """conditions: {input: value} or a table. Returns the same with composition, thickness and band gap of the film."""
    X = pd.DataFrame([conditions]) if isinstance(conditions, dict) else conditions.copy()
    X["Se_x"], X[GAP], X["Thickness_um"] = film.se, gap_of(film, reported), film.thickness_um
    return X[[p.key for p in PARAMETERS]].reset_index(drop=True)


def scaps_condition(film=None, lifetime=2.0, se=None):
    """Electrical conditions of the controlled SCAPS series (Group A). The band offset follows from the composition and a ZnO affinity of 4.30 eV."""
    x = film.se if film else se
    return {"Lifetime_ns": lifetime, "NA_cm3": 1e15, "Mu_p_cm2Vs": 2.0, "Mu_ratio": 5.0, "CBO_eV": float(affinity(x) - CHI_ZNO_REFERENCE), "S_interface_cms": 1e4,
            "Back_barrier_eV": 0.0, "T_front": 0.90, "Rs_ohmcm2": 1.0}


def sweep(run, key, x, conditions=None, reported=False):
    """{film: Response} along one electrical input. conditions: {film name: {input: value}} for one fixed condition each,
    or None for the average over the electrical conditions of the study's candidates (the same for every film)."""
    base = {f.name: preset(f, conditions[f.name] if conditions else references(run), reported) for f in FILMS}
    name = ("films", key, tuple(np.round(x, 12)), None if conditions is None else tuple(tuple(c.values()) for c in conditions.values()), reported)

    def calculate():
        found = {n: respond(run, b, key, x) for n, b in base.items()}
        if conditions is None:                                  # keep the comparison fair: a condition counts only if it is valid for all three films
            ok = np.logical_and.reduce([np.isfinite(r.Y[COLUMNS[0]]) for r in found.values()])
            keep = same_population(ok)
            found = {n: Response(r.key, r.x, r.base[keep].reset_index(drop=True), {k: np.where(ok, y, np.nan)[keep] for k, y in r.Y.items()}, r.domain, ok[keep].sum(0), r.predictions, int((~keep).sum()))
                     for n, r in found.items()}
        return found
    return run.remember(name, calculate)


@dataclass
class Comparison:
    conditions: pd.DataFrame        # electrical conditions, one row each
    Y: dict                         # {film: predictions}, same rows
    left_out: int

    def table(self, output):
        """Mean, median and spread of every film, and how often it is the best."""
        V = np.column_stack([self.Y[f.name][output] for f in FILMS])
        best = V.argmax(1)
        return pd.DataFrame({"Film": [f.name for f in FILMS], "Mean": V.mean(0), "Median": np.median(V, 0), "P10": np.percentile(V, 10, 0), "P90": np.percentile(V, 90, 0),
                             "Best in (%)": [100 * (best == i).mean() for i in range(len(FILMS))]})

    def pairs(self, output, tolerance):
        """Differences between two films under the same conditions. 'Equal': closer than the tolerance."""
        rows = []
        for i, a in enumerate(FILMS):
            for b in FILMS[i + 1:]:
                d = self.Y[a.name][output].to_numpy() - self.Y[b.name][output].to_numpy()
                rows.append({"Pair": f"{a.name} minus {b.name}", "Mean difference": d.mean(), "P10": np.percentile(d, 10), "P90": np.percentile(d, 90),
                             f"{a.name} ahead (%)": 100 * (d > tolerance).mean(), f"{b.name} ahead (%)": 100 * (d < -tolerance).mean(), "Equal (%)": 100 * (np.abs(d) <= tolerance).mean()})
        return pd.DataFrame([{"Pair": r["Pair"], "Mean difference": r["Mean difference"], "P10": r["P10"], "P90": r["P90"], "First ahead (%)": list(r.values())[4],
                              "Second ahead (%)": list(r.values())[5], "Equal (%)": r["Equal (%)"]} for r in rows])


def compare(run, count=300, reported=False):
    """The three films under the same electrical conditions: those of the first candidates of the study."""
    def calculate():
        conditions = references(run, count)
        X = {f.name: preset(f, conditions, reported) for f in FILMS}
        Y = {n: run.model.predict(x) for n, x in X.items()}
        ok = np.logical_and.reduce([(classify(X[n]) <= run.highest_domain) & physically_plausible(X[n], Y[n]) for n in X])
        if ok.sum() < 3:
            raise Unavailable("The electrical conditions of this study are outside the supported domain for the three films.")
        return Comparison(conditions[ok][list(ELECTRICAL)].reset_index(drop=True), {n: y[ok].reset_index(drop=True) for n, y in Y.items()}, int((~ok).sum()))
    return run.remember(("film comparison", count, reported), calculate)


def outputs_at(run, film, conditions, reported=False):
    """{output: value} of one film under one condition."""
    return run.model.predict(preset(film, conditions, reported)).iloc[0].to_dict()


def describe(film):
    return f"{film.name}: x = {film.se:g}, {film.thickness_um * 1000:.0f} nm"

