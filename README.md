# SOLVANTA

**Where Materials Meet Intelligence.** Intelligent Solar Cell Prediction & Multi-Objective Optimisation.

SOLVANTA searches for promising CdSe(x)Te(1-x) thin-film solar cells. You give a range for each of 12 material and device inputs. It samples up to 100,000 combinations, predicts Voc, Jsc, FF and PCE of each one with trained Gaussian Process models, and shows the best configurations, the trade-offs between them, how reliable each prediction is, and which inputs matter. Any configuration can be exported as a SCAPS-1D model for an independent check.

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

Configure a study once. All analyses then use the same ranges, fixed inputs and candidates.

1. **Define Parameters.** Enter a minimum and a maximum for each input and choose its unit. Equal values keep an input fixed. *Use a film* fills in the measured values of C-103, C-104 or C-105.
2. **Select Objectives.** Choose any combination of Voc, Jsc, FF and PCE, the number of candidates (1,000 to 100,000) and the random seed.
3. **Explore Results.** Eight sections, each for one question:

| Section | Question |
|---|---|
| Best designs | Which configurations are best, why, and what does each one give up? |
| Distribution | How good are the designs in these ranges, and which quantities move together? |
| Influence | Which inputs matter most, and in which direction (Sobol indices, SHAP)? How does the effect of one input depend on a second one? |
| Response | How does performance change with one input, also at several values of a second one (PDP, ICE, scenarios)? |
| Interactions | Which inputs have to be chosen together (pair shares, map, contours, 3D)? |
| Materials | Which of the three films is best, and when does the order change? What does selenium do? |
| Reliability | How certain are the predictions, and which design stays good when unknown inputs vary? |
| Downloads | Tables, report, and a ZIP file with the complete study |

Three pages work without a study: **Single Prediction** (one cell), **SCAPS Collection** (configurations collected from any view, compared and exported together) and **Model and Limits** (validation, equations, methods).

| Response | Materials |
|---|---|
| ![Response](docs/screenshots/response.png) | ![Materials](docs/screenshots/materials.png) |

More: [user guide](docs/USER_GUIDE.md), [results](docs/screenshots/results.png), [best designs and alternatives](docs/screenshots/designs.png), [explained selection](docs/screenshots/explanation.png), [influence](docs/screenshots/influence.png), [one input depending on another](docs/screenshots/conditional.png), [SCAPS collection](docs/screenshots/collection.png), [parameters](docs/screenshots/parameters.png), [objectives](docs/screenshots/objectives.png), [phone](docs/screenshots/phone.png).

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
- **PCE.** PCE = Voc × Jsc × FF / 100 (at 100 mW/cm²) from the three predicted values is used for ranking, Pareto set, analyses and exports. The separately predicted *direct PCE* is shown for comparison and can be chosen as the objective instead. On 996 separate cells the rebuilt value was closer to SCAPS (average error 0.228 against 0.266 points). The difference between both is a consistency check, not an uncertainty.
- **Uncertainty.** The variance of the original Gaussian Processes, multiplied by a factor from 509 simulations that were not used for training (Group C). For the rebuilt PCE the three errors are combined with their measured correlation. On the 996 separate cells the 90% interval contained 87% (Voc), 88% (Jsc), 92% (FF) and 90% (PCE) of the SCAPS results. It describes the difference from SCAPS only.
- **Prediction domain.** *In domain*: all inputs inside the trained ranges. *Extrapolation, exploratory only*: only the thickness (up to 4 µm) or only the lifetime (up to 200 ns) is beyond, which was tested. *Unsupported*: everything else, such as doping above 3 × 10¹⁶ cm⁻³. Unsupported candidates are never recommended, exploratory ones only after you accept it.
- **Which candidates can be recommended.** Predictions must be physically plausible: positive Voc below the band gap, positive Jsc below the photon limit, FF below 90%, PCE below 33.7%, and at most 1.5 points between the two PCE values.
- **Individual best.** The candidate with the highest prediction for one objective.
- **Best balance.** The candidate whose largest shortfall from any individual maximum is smallest, in percent of that maximum. There are no weights.
- **Common high-performing configuration.** Reported only if a candidate reaches at least 90% of the individual maximum in every selected objective. The 90% is a convention, set in `src/optimisation.py`.
- **Recommended candidates.** Best of each objective, best balance, most conservative (highest lower bound of the 90% interval), most tolerant (keeps its PCE best when all inputs deviate by up to 10% of their range) and up to four clearly different Pareto-optimal alternatives. A candidate with several roles is listed once. The alternatives have their own cards with gains and sacrifices against the reference, calculated from unrounded predictions. Their titles are written from these numbers; the words and limits are in `src/alternatives.py`.
- **Every selection is explained.** Each name with ⓘ opens its rule, equations, calculation with the numbers of the study, competing candidates and limits. The explanations (`src/explain.py`) read the intermediate values that the selection itself kept, so the two cannot differ. Files: one PDF and one JSON for all strategies, and a CSV with each ranking.
- **Average curves and maps** use the same configurations at every point. Without this rule, cells whose current falls to zero would drop out exactly where they are poor, and the curve would look too good there.
- **SCAPS export.** The `.def` and `.abs` files follow the equations and the template of the training simulations. The writer reproduces all 3,395 original model files. Exported files are checked for structure. One was also loaded and run in SCAPS 3.3.09 (23.5% PCE against 22.9% predicted). Copy the `.abs` file into the `absorption` folder of SCAPS before you load the `.def` file, otherwise SCAPS continues with another absorption. Example: [docs/examples](docs/examples/SCAPS_package_film_C-105.zip).

More about every method: page *Model and Limits*, and [DEVELOPMENT_TRACKER.md](DEVELOPMENT_TRACKER.md).

## Accuracy

Compared with SCAPS, inside the trained ranges:

| | Voc | Jsc | FF | Direct PCE | Rebuilt PCE |
|---|---|---|---|---|---|
| R², five-fold cross-validation | 0.986 | 0.995 | 0.988 | 0.994 | 0.995 |
| Average error, cross-validation | 0.013 V | 0.39 mA/cm² | 1.3 points | 0.27 points | 0.23 points |
| R², 996 separate SCAPS cells | 0.988 | 0.995 | 0.989 | 0.994 | 0.996 |
| Average error, 996 separate SCAPS cells | 0.012 V | 0.38 mA/cm² | 1.3 points | 0.27 points | 0.23 points |

## Known limitations

- Predictions follow SCAPS, including its assumptions. Agreement with SCAPS is not experimental validation, and no cell was fabricated for this model.
- Do not trust predictions for doping above 3 × 10¹⁶ cm⁻³. In tests the average error there was 70 mV in Voc, 5.6 points in FF and 1.1 points in rebuilt PCE, and the 90% interval held only 53 to 63% of the results for Voc, FF and PCE.
- Rebuilding PCE is not better everywhere: for lifetimes of 50 to 200 ns its average error was 0.45 points, against 0.37 for the direct prediction.
- The simulations contain no link between selenium and lifetime. Passivation by selenium, which the literature discusses, is therefore not part of any result.
- The C-104 thickness (390 nm) is provisional. Lifetime, doping and mobility of the films were not measured.
- The search evaluates random candidates. It finds good configurations, not the mathematical optimum. More candidates or narrower ranges come closer.
- With the full ranges the best cells have a long lifetime and low resistance, as expected. The tool is most useful when measured inputs are fixed and only the free ones vary.
- Lifetime, doping and mobility ranges come from the literature or are assumptions, not from measurements on these films.
- The model describes this CdSeTe cell structure only.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

The tests use the real model. They compare predictions and standard deviations with the original research model, the analyses with functions whose answer is known, the SCAPS files with original ones, and open every page of the application. All files together take about one minute if they run side by side, for example with one process per file.

## Deployment

**Streamlit Community Cloud:** create an app from this repository with `app.py` as the main file and Python 3.11 or newer. No secrets are needed.

**Any other server:** `streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true`

On a laptop, 10,000 candidates took 1.2 seconds and 100,000 took 9 to 18 seconds. An analysis takes up to 4 seconds when it is opened first and is kept afterwards. On a small shared server, set the environment variable `SOLVANTA_MAX_CANDIDATES` (for example `25000`) to lower the limit. Results stay in the memory of the browser session; nothing is stored.

## Structure

```
app.py                  pages and navigation
components/             interface: one file per page or section
src/                    science: units, checks, sampling, model, optimisation, uncertainty, analyses, films, SCAPS export
models/                 trained model and its uncertainty data
assets/                 style, icon, and the SCAPS template with the reference absorption table
data/                   existing SCAPS results for comparisons (not in the repository, see data/README.md)
docs/                   user guide, screenshots, example SCAPS package
tests/                  automated tests
tools/                  how the model file and the research data were exported
```

Fonts: STIX Two Text, SIL Open Font License (`static/fonts/OFL.txt`).
