# SOLVANTA

**Where Materials Meet Intelligence.** Intelligent Solar Cell Prediction & Multi-Objective Optimisation.

SOLVANTA searches for promising CdSe(x)Te(1-x) thin-film solar cells. You give a range for each of 12 material and device inputs. It samples up to 100,000 combinations, predicts Voc, Jsc, FF and PCE of each one with trained Gaussian Process models, and shows the best configurations and the trade-offs between them.

![Start page](docs/screenshots/home.png)

> All results are machine-learning predictions of **simulated** (SCAPS-1D) cells. They are not measurements, not new SCAPS simulations and not fabricated cells. Check promising configurations with SCAPS before fabrication.

## Start it on your computer

Python 3.11 or newer is needed.

```
git clone https://github.com/A-Kabir-R/SOLVANTA.git
cd SOLVANTA
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The application opens at http://localhost:8501.

## How to use it

1. **Define Parameters.** Enter a minimum and a maximum for each input and choose its unit. Changing the unit converts the numbers, so the physical range stays the same. Equal values keep an input fixed. A warning appears if a range leaves the range the model was trained on.
2. **Select Objectives.** Choose any combination of Voc, Jsc, FF and PCE, the number of candidates (1,000 to 100,000) and the random seed.
3. **Explore Results.** See the best balance, the individual maxima, Pareto-optimal alternatives and a comparison of all inputs and outputs. Download the best configurations (CSV), all predictions (CSV) or a report (PDF).

| Define Parameters | Explore Results |
|---|---|
| ![Parameters](docs/screenshots/parameters.png) | ![Results](docs/screenshots/results.png) |

More pictures: [objectives](docs/screenshots/objectives.png), [comparison and trade-offs](docs/screenshots/comparison.png), [phone](docs/screenshots/phone.png).

## Inputs

| Input | Name in the files | Unit in the model | Trained range | Other units |
|---|---|---|---|---|
| Selenium content x | `Se_x` | fraction | 0.09 to 0.36 | % |
| Band gap | `Eg_eV` | eV | 1.34 to 1.51, depending on x | meV |
| Absorber thickness | `Thickness_um` | µm | 0.18 to 3.3 | nm, mm |
| Carrier lifetime | `Lifetime_ns` | ns | 0.03 to 50 | ps, µs, ms, s |
| Acceptor doping | `NA_cm3` | cm⁻³ | 10¹⁴ to 3 × 10¹⁶ | m⁻³ |
| Hole mobility | `Mu_p_cm2Vs` | cm²/V·s | 0.1 to 100 | m²/V·s |
| Mobility ratio µn/µp | `Mu_ratio` | none | 1 to 10 | |
| Conduction-band offset | `CBO_eV` | eV | -0.2 to 0.3 | meV |
| Interface recombination velocity | `S_interface_cms` | cm/s | 10² to 10⁶ | m/s |
| Back-contact barrier | `Back_barrier_eV` | eV | -0.1 to 0.4 | meV |
| Front transmission | `T_front` | fraction | 0.80 to 0.95 | % |
| Series resistance | `Rs_ohmcm2` | Ω·cm² | 0.1 to 5 | mΩ·cm² |

**Band gap and composition belong together.** The composition alone gives Eg(x) = 1.481 (1 - x) + 1.67 x - 0.64 x (1 - x) eV, and the training simulations used gaps up to 0.06 eV above or below that value. So each candidate gets a gap that lies in your range and fits its selenium content: 1.35 to 1.47 eV for x = 0.24, for example. If your gap does not fit your selenium content, the application warns you and treats those candidates as outside the trained range. The model file stores this input as the distance from Eg(x) (`dEg_total_eV`); `src/prediction.py` converts it.

The model's own order is different (`Thickness_um` first) and is applied inside `src/prediction.py`. Constant in all training simulations: 50 nm ZnO, 500 nm FTO, 300 K, AM1.5G, shunt resistance 2,000 Ω·cm², band-gap bowing 0.64 eV. Temperature is therefore not an input.

## Method

- **Sampling.** Scrambled Sobol sequence in 12 dimensions (SciPy). The first N points are used, so the requested count is never rounded. Six inputs are sampled evenly on a logarithmic scale, as in the training data. The same seed, count and ranges give the same candidates.
- **Prediction.** Four trained estimators behind one interface, `FourOutputModel.predict`. Details: [models/README.md](models/README.md).
- **PCE check.** PCE is predicted directly. Voc × Jsc × FF / 100 is shown separately and never replaces it.
- **Which candidates can be recommended.** Predictions must be physically plausible: positive Voc below the band gap, positive Jsc below the photon limit, FF below 90%, PCE below 33.7%, and at most 1.5 points between the two PCE values. Candidates outside the trained ranges are only recommended if you allow it.
- **Individual best.** The candidate with the highest prediction for one objective.
- **Best balance.** The candidate whose largest shortfall from any individual maximum is smallest, in percent of that maximum. There are no weights.
- **Common high-performing configuration.** Reported only if a candidate reaches at least 90% of the individual maximum in every selected objective. The 90% is a convention, set in `src/optimisation.py`.
- **Pareto-optimal alternatives.** Candidates that no other candidate beats in all selected objectives. Up to four are listed: they differ most from each other, gain more than the typical model error in at least one objective, and give up at most 25% in any.

## Accuracy

Compared with SCAPS, inside the trained ranges:

| | Voc | Jsc | FF | PCE |
|---|---|---|---|---|
| R², five-fold cross-validation | 0.986 | 0.995 | 0.988 | 0.994 |
| Average error, cross-validation | 0.013 V | 0.39 mA/cm² | 1.3 points | 0.27 points |
| R², 996 separate SCAPS cells | 0.988 | 0.995 | 0.989 | 0.994 |

## Known limitations

- Predictions follow SCAPS, including its assumptions. Agreement with SCAPS is not experimental validation, and no cell was fabricated for this model.
- Do not trust predictions for doping above 3 × 10¹⁶ cm⁻³. In tests the average PCE error was 1.21 points there, and 1.75 points when thickness, lifetime and doping all left their ranges.
- The search evaluates random candidates. It finds good configurations, not the mathematical optimum. More candidates or narrower ranges come closer.
- With the full ranges the best cells have a long lifetime and low resistance, as expected. The tool is most useful when measured inputs are fixed and only the free ones vary.
- Lifetime, doping and mobility ranges come from the literature or are assumptions, not from measurements on these films.
- The model describes this CdSeTe cell structure only.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

The tests use the real model. They compare it with predictions of the original research model, check every unit conversion, the sampling, the Pareto set (against brute force), the downloads and the complete application.

## Deployment

**Streamlit Community Cloud:** create an app from this repository with `app.py` as the main file and Python 3.11 or newer. No secrets are needed.

**Any other server:** `streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true`

A run of 100,000 candidates took 9 to 14 seconds on a laptop and uses four threads. On a small shared server, set the environment variable `SOLVANTA_MAX_CANDIDATES` (for example `25000`) to lower the limit. Results stay in the memory of the browser session; nothing is stored.

## Structure

```
app.py                  pages and navigation
components/             interface: inputs, objectives, sampling, results, illustrations
src/                    science: units, parameters, checks, sampling, model, optimisation, exports
models/                 trained model
assets/, static/        style, icon and fonts
tests/                  automated tests
tools/export_model.py   how the model file was made from the research model
```

Fonts: STIX Two Text, SIL Open Font License (`static/fonts/OFL.txt`).
