"""The 12 inputs and the four outputs: names, units, trained ranges and physical limits.

Ranges are the sampling ranges of the 2,041 training simulations (Group B, parameter_table.csv of the research project).
The researcher enters the band gap. The model learned it relative to the gap of the composition; src/prediction.py converts it.
"""
from dataclasses import dataclass

from .unit_conversion import convert, options


@dataclass(frozen=True)
class Parameter:
    key: str            # column name used by the trained model (except the band gap, see MODEL_GAP)
    name: str
    symbol: str
    quantity: str       # which units are allowed
    unit: str           # unit used in training
    low: float          # trained range, in the training unit
    high: float
    log: bool           # sampled and learned on a log10 scale
    floor: float        # physical limits, in the training unit
    ceiling: float
    group: str
    help: str

    @property
    def units(self):
        return options(self.quantity)

    def to_model(self, value, unit):
        return convert(value, self.quantity, unit, self.unit)

    def from_model(self, value, unit):
        return convert(value, self.quantity, self.unit, unit)


@dataclass(frozen=True)
class Output:
    key: str
    name: str
    symbol: str
    unit: str
    decimals: int
    typical_error: float    # mean absolute error in five-fold cross-validation on the training simulations
    error_unit: str


GAP = "Eg_eV"               # band gap, as entered and exported
MODEL_GAP = "dEg_total_eV"  # the same quantity as the trained model reads it: band gap minus band_gap(Se_x)
GAP_MARGIN = 0.06           # eV; in the training simulations the gap was at most this far from band_gap(Se_x)

TINY = 1e-300               # "greater than zero" for quantities that are used as a logarithm
MATERIAL, TRANSPORT, INTERFACE, CELL = "Absorber material", "Carrier transport", "Junction and contact", "Optics and circuit"

PARAMETERS = (
    Parameter("Se_x", "Selenium content", "x", "fraction", "fraction", 0.09, 0.36, False, 0, 1, MATERIAL,
              "x in CdSeₓTe₁₋ₓ, the selenium share of Se + Te. The percentage is 100·x, not the atomic percentage of the whole compound."),
    Parameter(GAP, "Band gap", "Eg", "energy", "eV", 1.34, 1.51, False, 0.9, 2.2, MATERIAL,
              "Optical band gap of the CdSeTe layer, for example from a Tauc plot. The model was trained with gaps up to 0.06 eV above or below "
              "the value calculated from the selenium content, so each candidate gets a gap that fits its composition."),
    Parameter("Thickness_um", "Absorber thickness", "d", "length", "µm", 0.18, 3.3, True, TINY, 100, MATERIAL,
              "Thickness of the CdSeTe layer."),
    Parameter("Lifetime_ns", "Carrier lifetime", "τ", "time", "ns", 0.03, 50, True, TINY, 1e6, TRANSPORT,
              "Bulk recombination lifetime in the absorber."),
    Parameter("NA_cm3", "Acceptor doping", "N_A", "concentration", "cm⁻³", 1e14, 3e16, True, TINY, 1e21, TRANSPORT,
              "Acceptor concentration of the p-type absorber."),
    Parameter("Mu_p_cm2Vs", "Hole mobility", "µp", "mobility", "cm²/V·s", 0.1, 100, True, TINY, 1e4, TRANSPORT,
              "Hole mobility in the absorber."),
    Parameter("Mu_ratio", "Mobility ratio", "µn/µp", "ratio", "ratio", 1, 10, True, TINY, 1e4, TRANSPORT,
              "Electron mobility divided by hole mobility. It has no unit."),
    Parameter("CBO_eV", "Conduction-band offset", "CBO", "energy", "eV", -0.2, 0.3, False, -2, 2, INTERFACE,
              "Offset at the CdSeTe/ZnO junction. Positive is a spike, negative is a cliff."),
    Parameter("S_interface_cms", "Interface recombination velocity", "S", "velocity", "cm/s", 1e2, 1e6, True, TINY, 1e7, INTERFACE,
              "Recombination velocity at the CdSeTe/ZnO junction. It cannot exceed the thermal velocity, 10⁷ cm/s."),
    Parameter("Back_barrier_eV", "Back-contact barrier", "φb", "energy", "eV", -0.1, 0.4, False, -2, 2, INTERFACE,
              "Barrier for holes at the back contact. Zero means flat bands."),
    Parameter("T_front", "Front transmission", "T", "fraction", "fraction", 0.80, 0.95, False, TINY, 1, CELL,
              "Share of the sunlight that enters the cell. One value for all wavelengths."),
    Parameter("Rs_ohmcm2", "Series resistance", "Rs", "area_resistance", "Ω·cm²", 0.1, 5, False, 0, 1000, CELL,
              "Series resistance of the complete cell."),
)
BY_KEY = {p.key: p for p in PARAMETERS}

OUTPUTS = (
    Output("Voc_V", "Open-circuit voltage", "Voc", "V", 3, 0.013, "V"),
    Output("Jsc_mAcm2", "Short-circuit current density", "Jsc", "mA/cm²", 2, 0.39, "mA/cm²"),
    Output("FF_pct", "Fill factor", "FF", "%", 1, 1.3, "points"),
    Output("PCE_pct", "Power conversion efficiency, predicted directly", "Direct PCE", "%", 2, 0.27, "points"),
)
DIRECT = "PCE_pct"                          # PCE of the fourth estimator
REBUILT = "PCE_from_Voc_Jsc_FF_pct"         # Voc x Jsc x FF / 100: the efficiency used everywhere unless the researcher chooses DIRECT
TARGETS = OUTPUTS[:3] + (Output(REBUILT, "Power conversion efficiency", "PCE", "%", 2, 0.23, "points"),)
OUTPUT_BY_KEY = {o.key: o for o in OUTPUTS + TARGETS}

FIXED_CONDITIONS = ("50 nm ZnO", "500 nm FTO", "300 K", "AM1.5G, 100 mW/cm²", "shunt resistance 2,000 Ω·cm²", "band-gap bowing 0.64 eV")


def rebuilt_pce(voc, jsc, ff):
    """PCE in % from Voc (V), Jsc (mA/cm²) and FF (%) for an incident power of 100 mW/cm²."""
    return voc * jsc * ff / 100


def band_gap(se_x):
    """Band gap in eV calculated from the composition, as in the training simulations."""
    return 1.481 * (1 - se_x) + 1.67 * se_x - 0.64 * se_x * (1 - se_x)
