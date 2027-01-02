# Development tracker

State: 2 January 2027. Scope: enhancement of the existing application (commit d381d04). The trained model, the datasets and the SCAPS files of the research project were only read. Nothing was trained, one exported cell was run in SCAPS at the user's request, no data were generated except extra predictions of the existing model.

**Status words:** *Completed and verified* (tests and a check in the running application), *Implemented but partially verified*, *Partially implemented*, *Blocked by missing artifacts*, *Deferred*.

## 1. Completion matrix

| ID | Feature | Before | Done now | Status | Limits |
|---|---|---|---|---|---|
| F01 | Rebuilt PCE | Shown, but ranking used direct PCE | Rebuilt PCE decides everywhere; direct PCE for comparison or as a chosen objective; difference shown as a consistency check | Completed and verified | Worse than direct PCE for lifetimes of 50 to 200 ns (0.45 against 0.37 points) |
| F02 | Prediction uncertainty | Missing | Variance of the original Gaussian Processes, conformal scaling on Group C, correlated propagation to PCE, coverage on other cells | Completed and verified | Group C had been looked at in earlier rounds. Describes the error against SCAPS only |
| F03 | Prediction domain | One flag, inside or outside | Three classes with reasons; doping above the range never recommended; acknowledgement for exploratory candidates; distance to the training data | Completed and verified | Inside every single range does not mean that each combination is well covered |
| F04 | Single prediction | Missing | Own page: 12 inputs with units, presets, intervals, domain, checks, derived quantities, CSV and PDF | Completed and verified | |
| F05 | Sensitivity | Missing | One input at a time, partial dependence, single curves, research importance and SHAP | Completed and verified | The number of grid points is fixed (41) |
| F06 | Two inputs | Missing | Every pair: map, contours, 3D surface, maximum and best design marked, unsupported area left empty | Completed and verified | Grid of 21 x 21 |
| F07 | Three films | Missing | Presets, same electrical conditions for all films, sweeps, paired differences, crossovers | Completed and verified | C-104 thickness is provisional; no electrical values were measured |
| F08 | Conservative and robust designs | Missing | Highest lower bound; 128 designs under up to 64 common scenarios with mean, percentiles, worst case, spread; Pareto choice | Completed and verified | Scenario ranges are assumptions, not probabilities |
| F09 | SCAPS export | Missing | `.def`, `.abs`, script, tables, manifest, instructions | Completed and verified | One package was run in SCAPS, the others are checked for structure |
| F10 | Numerical tests | Fixed limit of 1e-10 without a reason | Limit derived from machine precision and the size of the summed terms; 261 tests | Completed and verified | |
| F11 | Interface | Three steps, one long result page | Eight sections by question, three extra pages, phone layout. Refined: every selection opens an explanation in a window | Completed and verified | Checked locally in Edge at 1280 and 390 px, not on the public server |
| F12 | Transparency | README only | Page *Model and Limits* with numbers calculated from the data, README, user guide | Completed and verified | |
| F13 | Not defined | | The source text has a section 13 (procedure) but no feature with this number | No requirement | |
| F14 | One study, automatic analyses | Missing | One study object keeps settings and results; each section is calculated when it is opened | Completed and verified | |
| F15 | Validation and benchmarks | Two tables in the README | Errors per data group from existing SCAPS results, with sample counts, MAE, RMSE, R2, bias, role of each group | Partially implemented | **No specification was supplied.** Missing requirements have to be added |
| F16 | Scenarios and film ranking | Missing | 3 to 5 values of any second input, conditional optimum, crossovers, selenium analysis, split of PCE differences, matching SCAPS points | Completed and verified | SCAPS points exist only for matching conditions |
| F17 | SCAPS package for a candidate | Missing | From every recommended, Pareto, single, film or collected configuration, with identity and checksums | Completed and verified | As F09 |
| F18 | Explained alternatives | Up to four, without reasons | Roles, numeric reasons, trade-offs, domain, comparison of all inputs. Refined: a table of the best design for each objective, and separate cards for alternatives with descriptive titles, gains and sacrifices. Every strategy is explained step by step with the numbers of the study | Completed and verified | Best of the evaluated candidates, not a proven optimum |
| F19 | Usability of analyses | | Refined: concise table of best designs, explanations in two levels, two-column cards, details and export in a window, shorter text on PCE in step 2. Question as heading, *How to read this*, observations with numbers, downloads | Completed and verified | No test with independent users |
| F20 | Independent review | | Section 3 of this file | Completed and verified | |
| F21 | Export from every analysis | Missing | Inspector in every section and one SCAPS collection | Completed and verified | As F09 |

The report correction (`Final_Report.pdf` of folder 07: sensible units for training, inference and file size) is recorded in section 7.

## 2. Requirement traceability

| ID | Code | Tests |
|---|---|---|
| F01 | `src/parameters.py`, `src/optimisation.py`, `src/pipeline.py` | `test_optimisation`, `test_exports` |
| F02 | `src/uncertainty.py`, `src/prediction.py`, `models/uncertainty.json` | `test_uncertainty` |
| F03 | `src/validation.py` | `test_sampling_and_checks` |
| F04 | `components/predict.py`, `src/configuration.py`, `src/physics.py` | `test_pages`, `test_configuration_and_scaps` |
| F05, F06, F14, F16 | `src/analysis.py`, `src/influence.py`, `components/response.py`, `interactions.py`, `influence.py`, `candidates.py` | `test_analysis`, `test_influence`, `test_views` |
| F07, F16 | `src/films.py`, `components/materials.py` | `test_films_robust_alternatives` |
| F08 | `src/robust.py`, `components/reliability.py` | `test_films_robust_alternatives` |
| F09, F17, F21 | `src/scaps_export.py`, `components/inspector.py`, `collection.py`, `assets/scaps/` | `test_configuration_and_scaps`, `test_pages` |
| F12, F15 | `components/model_info.py`, `src/reference.py` | `test_films_robust_alternatives`, `test_pages` |
| F18 | `src/alternatives.py`, `src/explain.py`, `src/explain_export.py`, `components/overview.py`, `components/explanation.py` | `test_films_robust_alternatives`, `test_explain`, `test_app` |
| F19 | `src/charts.py`, `src/findings.py`, `components/ui.py`, `downloads.py` | `test_views`, `test_views_of_special_studies`, `test_study_archive` |

## 3. Review findings

| Severity | Finding | Evidence | Change |
|---|---|---|---|
| High | Ranking used the less accurate PCE | 996 cells: 0.266 against 0.228 points | Rebuilt PCE |
| High | With permission to extrapolate, doping above 3e16 cm-3 could be recommended | Group D: Voc error 70 mV instead of 11, FF 5.6 points instead of 1.3 | Excluded always |
| High, found during this work | Average curves lost configurations where their current is zero, so poor regions looked too good | Best thickness came out as 2.47 um at every lifetime. With a fixed population: 0.18 um at 0.03 ns, 2.47 um at 1.22 ns, 2.85 um at 50 ns | Same configurations at all points of a curve, of all scenario curves and of a map |
| Medium, found during this work | Different numbers of configurations fit the band-gap limits at the ends of the range, which bent the curve | Jump at the ends of the band-gap curve | Changes are averaged from point to point (accumulated local effects) |
| Medium | Predictions had no error estimate | | F02 |
| High, found in the SCAPS run | Without the `.abs` file in its own folder, SCAPS reports an error and continues with an internal absorption model | PCE 23.25% instead of 23.53% for the same cell | Package folders have the names of the SCAPS folders (`def` instead of `device`); warning in the package, the application and the guide |
| Low | Tolerance of the block test had no basis | Terms of up to 1.9 million are summed for FF; rounding of 1e-10 is normal | Limit from machine precision, and an upper limit for that limit |
| Low | Page 1 of the PDF report was nearly empty; on phones the candidate table, legends and the interval plot were cut | Screenshots | Order and layout changed |

Open, not defects of the code: see section 8.

## 4. Decisions

| Decision | Reason | Rejected |
|---|---|---|
| Variance from the original model, scaled with Group C | Uses the real Gaussian Process. The scaling replaces the assumption of normally distributed errors: factors 1.41 to 1.68 at 90%, where a normal distribution gives 1.64, so the plain intervals of Voc and Jsc would have been too wide | Training residuals (not independent); a second calibration on the benchmark (would leave no clean check) |
| Coverage reported on the 996 benchmark cells | They were used neither for training nor for calibration | Reporting coverage on Group C |
| Thickness up to 4 um or lifetime up to 200 ns are exploratory only one at a time | Errors stayed small in the single tests and rose to 1.8 points when all three inputs were outside | One large extrapolation area |
| Sobol indices for the study, SHAP for the direction | Indices include interactions and have a known meaning; the research SHAP values describe the full ranges, not the study | Reusing the importance of the report for every study |
| Partial dependence with 150 evenly spread candidates | Compared with 1,500 candidates the average PCE differs by at most 0.16 points (lifetime, thickness, doping), below the model error of 0.23. A curve takes about one second | All candidates (slow, same message) |
| Film conditions default to the SCAPS series | Existing SCAPS points can then be shown | Invented *typical* electrical values |
| No scenario in which the lifetime rises with selenium | The project has no data for this relation | Assuming a relation from the literature |
| Averages are never exported as one cell | No such cell exists | A DEF file from averaged inputs |
| `data/scaps_results.csv` stays out of Git | Unpublished results of the thesis | Publishing it without asking |
| Plotly only for contours and 3D | Altair has neither | A second library for all figures |
| Only the open section is calculated | The first result appears quickly | Calculating all analyses after each run |

## 5. Before and after

| | Before | Now |
|---|---|---|
| Figures on the result page | 1 scatter plot | Scatter; histograms or cumulative curves; correlation map; influence bars; SHAP dots, dependence and waterfall; curves for one input, all inputs and scenarios; interaction bars; map, contours, 3D; film curves, shares, distributions and split; intervals; robust designs; parity plots |
| Controls | Axes of the plot, candidates to compare | One to five per section, each with a default that gives a complete result |
| Downloads | 2 CSV, 1 PDF | These, a study ZIP, data and figure of every plot, prediction CSV, PDF and JSON, SCAPS packages |
| Tests | 90 | 261 |

## 6. SCAPS export by analysis

| View | What can be exported | How |
|---|---|---|
| Best designs | Every recommended and every Pareto candidate | Exact candidate |
| Distribution | The real candidates closest to the minimum, median, percentiles and maximum | Exact candidate |
| Influence, one configuration | The explained configuration | Exact |
| Influence, whole study; correlations; variance shares | Nothing: no single cell stands behind them | *One configuration* in the same section explains and exports a real cell |
| Response | A point of a curve | One configuration: the same inputs, evaluated again. Average: a contributing configuration |
| Interactions | A point of the map | As above |
| Materials | Each film under the chosen condition, and both films at a crossover | Evaluated again and marked as reconstructed |
| Reliability | The balanced design in its worst, median and best scenario | Evaluated again |
| Single Prediction | The entered cell | Exact |
| SCAPS Collection | One or all collected configurations | One folder each, with a common table |

Cells that are physically impossible or whose absorption file cannot be built are exported as tables only, with the reason.

## 7. Verification

| Check | Result |
|---|---|
| Automated tests | 261 passed |
| Predictions against the original scikit-learn model, 300 rows | Largest difference below 1e-9 |
| Standard deviations against the same model, 300 rows | Relative difference 4e-12 |
| Exported SCAPS models against all originals | 3,395 `.def` and 3,395 `.abs` files identical except for comment lines |
| Package of candidate 4,843 in SCAPS 3.3.09, at the user's request | All values loaded correctly. SCAPS 0.953 V, 29.80 mA/cm2, 82.8%, PCE 23.5%; predicted 0.941 V, 29.60 mA/cm2, 82.2%, 22.9%. All inside the 90% intervals |
| Coverage of the 90% interval, 996 cells | Voc 87%, Jsc 88%, FF 92%, direct PCE 93%, rebuilt PCE 90% |
| Sobol indices, interactions, Shapley values | Agree with the exact values of known functions |
| Film crossover C-103 and C-105 | Predicted at 2.9 ns. SCAPS: C-105 leads at 0.3 and 2 ns, C-103 at 10 ns |
| Recommended candidate of the earlier study (seed 2027, 10,000) | Still candidate 4,843: PCE 22.9% |
| Application in Edge | All sections and pages at 1280 and 390 px, no errors |
| Report `Final_Report.pdf` | Times in s, ms or us and sizes in KB or MB instead of 0.00. No ranking changed |

**Time on the development laptop:** study of 1,000 / 10,000 / 100,000 candidates 0.2 / 1.2 / 9 to 18 s; reasons for the recommendations 1.2 s; average curve 1.3 s; three scenarios 3.8 s; map 3.3 s; variance shares 2.9 s; SHAP 3.6 s; robust designs 3.0 s. Complete study as ZIP with 25 figures in two formats: 50 s. Opening a finished section again costs nothing.

## 8. Unresolved

| Point | Needed |
|---|---|
| F15 has no specification | The missing text |
| Only one exported model was run in SCAPS | A few more, for example cells at the edges of the ranges |
| C-104 thickness: 390 or 290 nm | Original record |
| Optical gaps of C-104 and C-105 are swapped between two tables of the project report | Original Tauc evaluation |
| Lifetime, doping and mobility of the films | Measurements (TRPL, Hall) |
| Relation between selenium and lifetime | Measurements on films with different composition |
| Public deployment with the new packages (Plotly, vl-convert) | A test on Streamlit Cloud after the push |

**Observations on the selection rules (2 January 2027).** Found while the explanations were written. None is a programming error, and the rules were not changed.

| Rule | Observation | Measured | Possible change, needs a decision |
|---|---|---|---|
| Most tolerant | Deviations stop at the edge of a range, so a candidate near an edge deviates less | 12 studies of 5,000 candidates: the winner had 3.7 inputs near an edge, the shortlist 2.7. With mirrored deviations, 11 of 12 winners stay the same | Mirror the deviations at the edge |
| Most tolerant | 32 scenarios give a rough percentile | With 512 scenarios, 10 of 12 winners stay the same. The 10th percentile changes by at most 0.2 points | More scenarios for the best candidates |
| Most tolerant | The deviation is a share of the entered range, not a physical tolerance. On a logarithmic scale it is a factor: about 2 for the lifetime in the full range | | Own tolerance for each input, if measured values exist |
| Most conservative | The 90% coverage was measured for typical cells, not for cells picked because their value is the highest | | Simulate several top candidates in SCAPS |
| Best balance | With four objectives, PCE counts in addition to Voc, Jsc and FF, from which it is calculated | | Choose the objectives deliberately |
| Pareto set | Differences far below the model error also count | | None, the filter for alternatives uses the model error |
| All | In 10 of these 12 studies the most tolerant and in 9 the most conservative candidate is also the one with the best PCE, so the roles are not independent confirmations | | |

**Useful next steps:** measure the lifetime first, since it causes the largest share of the variation; let one or two colleagues try the sections.

## 9. Changelog

- **Added:** uncertainty, domains, single prediction, analyses, films, robust designs, SCAPS export, collection, model page, study archive, user guide, this file.
- **Changed:** rebuilt PCE for ranking; objective key `PCE_from_Voc_Jsc_FF_pct`; doping beyond the range never recommended; CSV files have more columns (intervals, domain, difference between both PCE values); order of the PDF report.
- **Removed:** `components/results_display.py` and `docs/screenshots/comparison.png`, replaced by the new sections and pictures.
- **Dependencies:** `plotly` 7.3.0, `vl-convert-python` 1.9.0.post1.
- **Refinement of F18 and F19 (2 January 2027):** the selection is unchanged. In 13 studies (different seeds, counts and objectives) the reference, the Pareto set, the alternatives and the reasons were identical to the version before.
  - One rule for all differences, on the screen and in the PDF report: unrounded alternative minus unrounded reference. *Unchanged* means zero at the precision of the result table (1 mV, 0.01 mA/cm², 0.1 points FF, 0.01 points PCE). Losses below the typical model error are marked.
  - Titles name the largest gains (in typical model errors) and the largest loss (in percent). Alternatives with the same words get their own numbers.
  - The efficiency in the table and the cards is the one used for ranking. The column ΔPCE was replaced by the gains and sacrifices.
  - Names such as "Trade-off for Jsc (2)" in the CSV and PDF files are now "Alternative B: Higher current with reduced fill factor".
  - Limit: the gains of an alternative are often smaller than the 90% interval of a single prediction. The words *moderately*, *slightly* and *strongly* follow fixed limits that are a convention.
- **Refinement of F11, F18 and F19 (2 January 2027), explained selections:** an ⓘ beside every criterion opens a window with a quick explanation and the detailed calculation: best balance, each highest value, most conservative, most tolerant, Pareto set and alternatives.
  - The engine keeps its intermediate values (`Optimum.record`, `conservative()`, `tolerant()`), and the explanations read them. In 13 studies all selections were identical to the version before.
  - `test_explain` calculates every score, interval, percentile, filter and distance a second time in another way, for nine kinds of studies, ties, missing uncertainty and no eligible candidate.
  - Files: `selection.pdf`, `selection.json` and the folder `tables/selection` in the study ZIP. The same files can be downloaded on their own.
- **Refinement of F05 and F19 (2 January 2027), dependence on a second input:** the SHAP dependence plot is now the second view of a section that starts with predicted performance.
  - *Physical Response* (default): average curves of one output at a low, medium and high value of a second input (10, 50 and 90% of the supported range, on its own scale), a reading in words, a table and a bar chart. It uses the curves of the Response section (`family`), the same candidates in every condition (`conditional`) and one function for all numbers (`effects`).
  - *SHAP Dependence*: the former plot with *Colour by*, unchanged. New below it: mean and median in groups, with the number of candidates. Groups need both inputs, because the contributions of one input cancel out over its whole range.
  - Interaction: the largest distance of the curves from parallel. Below the typical model error "none", below twice this error "weak", above "clear". This is a convention, not a statistical test.
  - Turning points count from 10% of the span of the curve and a quarter of the typical model error; turns below the model error are marked as uncertain.
  - Checked against existing SCAPS results, without new simulations. Hole mobility on Voc, top against bottom third of its range, for short, medium and long lifetime: SCAPS +106, +29 and -58 mV, model +106, +24 and -56 mV (509 cells of Group C, not used for training). In the thickness series of Group A (0.3, 2 and 10 ns), the direction agrees wherever the change in SCAPS is larger than the typical model error.
  - **Corrected in the Response section (2 January 2027, decided by the user):** with selenium content as the changing input and band gap as the second one, the band gap was not held. It moved with the selenium content (for a label of 1.425 eV between 1.385 and 1.469 eV). Now it stays at the labelled value, and a curve ends where this gap no longer fits the composition (0.06 eV). All other pairs, maps and single curves are unchanged.
  - Limits: the average hides differences between candidates (their share is reported); candidates that fail a physical check anywhere on a curve are left out (26 of 150 for mobility and lifetime), so very poor cells are missing; a first calculation takes about 4 s.
