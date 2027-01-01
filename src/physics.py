"""Quantities that follow from the 12 inputs. Same equations and constants as the script that wrote the SCAPS models of the training data
(02_Python_Scripts/config.py of the research project)."""
import numpy as np
import pandas as pd

from .parameters import GAP

NV = 7.6e18                                         # cm⁻³, effective density of states of the absorber valence band
SIGMA_BULK, SIGMA_INTERFACE, VTH = 1e-14, 1e-12, 1e7        # cm², cm², cm/s
KT = 8.617333e-5 * 300                              # eV
RSH = 2000.0                                        # Ω·cm²
CHI_ZNO_REFERENCE = 4.30                            # eV, ZnO affinity of the controlled SCAPS series (Group A)

# column: (name, unit, equation)
DERIVED = {
    "Chi_absorber_eV": ("Electron affinity of the absorber", "eV", "4.282 + 0.35x + 0.30x(1 − x)"),
    "Chi_ZnO_eV": ("Electron affinity of ZnO", "eV", "absorber affinity − conduction-band offset"),
    "Permittivity": ("Relative permittivity", "", "18.52 − 3.08·Eg"),
    "Mu_n_cm2Vs": ("Electron mobility", "cm²/V·s", "hole mobility × mobility ratio"),
    "Nt_bulk_cm3": ("Bulk defect density", "cm⁻³", "1 / (σ·v·τ), σ = 10⁻¹⁴ cm², v = 10⁷ cm/s"),
    "Et_eV": ("Defect level above the valence band", "eV", "Eg / 2"),
    "Nt_interface_cm2": ("Interface defect density", "cm⁻²", "S / (σ·v), σ = 10⁻¹² cm², v = 10⁷ cm/s"),
    "Back_workfunction_eV": ("Work function of the back contact", "eV", "affinity + Eg − kT·ln(Nv/N_A) − back barrier"),
}


def affinity(se_x):
    return 4.282 + 0.35 * se_x + 0.30 * se_x * (1 - se_x)


def derive(X):
    """X: table with the 12 inputs in training units. Returns the derived quantities, one column per entry of DERIVED."""
    chi = affinity(X.Se_x)
    return pd.DataFrame({
        "Chi_absorber_eV": chi, "Chi_ZnO_eV": chi - X.CBO_eV, "Permittivity": 18.52 - 3.08 * X[GAP], "Mu_n_cm2Vs": X.Mu_p_cm2Vs * X.Mu_ratio,
        "Nt_bulk_cm3": 1 / (SIGMA_BULK * VTH * X.Lifetime_ns * 1e-9), "Et_eV": X[GAP] / 2, "Nt_interface_cm2": X.S_interface_cms / (SIGMA_INTERFACE * VTH),
        "Back_workfunction_eV": chi + X[GAP] - KT * np.log(NV / X.NA_cm3) - X.Back_barrier_eV}, index=X.index)
