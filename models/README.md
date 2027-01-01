# The trained model

`gaussian_process.npz` contains the final Gaussian Process of the research project: **four separately trained estimators**, one each for Voc, Jsc, FF and PCE, and their shared preprocessing.

| | |
|---|---|
| Training data | 2,041 SCAPS-1D simulations (Group B) of CdSe(x)Te(1-x) / ZnO / FTO cells |
| Kernel | Matérn, one length scale per input; nu = 2.5 for Voc, Jsc and PCE, nu = 1.5 for FF |
| Preprocessing | log10 of six inputs, then zero mean and unit variance |
| Source file | `Gaussian_Process.joblib`, 66 MB, MD5 `4732089787e8022349acc8e35ab8a541` |

The source file mostly holds matrices that are only needed during training. `tools/export_model.py` copies the numbers that a prediction needs: the scaled training inputs, the weights and the kernel settings. Nothing was trained again. On all 3,376 simulations of the research dataset the two versions differ by less than 1e-9.

Two consequences of this format:

- It is a plain number file. Loading it cannot run code, and it does not depend on a scikit-learn version.
- A Gaussian Process always contains its training inputs. Anyone who has this file can recover the inputs of the 2,041 training simulations and close estimates of their outputs. The original file has the same property.

## Uncertainty data

`uncertainty.json` holds what the standard deviations and intervals need in addition: noise terms of the four estimators, the correlation of the Voc, Jsc and FF errors (five-fold predictions of the 2,041 training cells), the calibration factors (509 cells of Group C) and the coverage measured on cells that were not used for the calibration. The variance itself is calculated from the training inputs in the model file. On 300 rows it agrees with the original scikit-learn model to a relative difference of 4e-12. Without this file the application shows *Uncertainty unavailable*.

`research_importance.csv` holds the permutation importance and SHAP results of the research project. They describe the full training ranges, not a user's study.

Both files are written by `tools/export_research_data.py`, which only reads the research project.
