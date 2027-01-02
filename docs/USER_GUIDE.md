# User guide

Configure a study once, then move between the sections. Nothing has to be entered twice.

## 1. Set up a study

1. **Define Parameters:** enter minimum and maximum of each input. Equal values fix an input. To study one of the films, press **Use a film**: it fixes composition, thickness and band gap. Lifetime, doping and mobility stay open, because they were not measured.
2. **Select Objectives:** choose what to maximise and how many candidates to evaluate. 10,000 is a good start. Use the same seed to repeat a study exactly.
3. Press **Evaluate**.

If a range leaves the trained ranges, a warning appears. Candidates beyond are evaluated but not recommended. Thickness up to 4 µm and lifetime up to 200 ns can be allowed with a checkbox. Doping above 3 × 10¹⁶ cm⁻³ can not.

## 2. Read the results

| You want to know | Open | Look at |
|---|---|---|
| Which cell should I consider first? | Best designs | The card on top. Its 90% interval says how far SCAPS may be from the prediction. |
| Which cell is best for one output? | Best designs | The table **Objective-specific best designs**. Bold green is the highest value found. |
| Why was this cell selected, and not another one? | Best designs | The names with ⓘ. A window explains the rule in words; **Detailed calculation** shows every step with your numbers. |
| What do I gain and lose with another one? | Best designs | The cards under **Alternative designs: gains and sacrifices**. Every number is the difference from the reference. |
| Is a good cell rare in my ranges? | Distribution | Distance between the median and the best candidate |
| Which input should I measure or control first? | Influence | The longest bar. The dark tick is the effect of the input alone; the rest needs other inputs. |
| Does more of an input help or harm? | Influence, *Direction* | Colour of the dots on the right side |
| Does this depend on a second input? | Influence, *Direction*, *Physical Response* | Three curves of the predicted output. Parallel: the inputs act separately. Different slopes: they have to be considered together. The sentence below the figure says which. |
| What is the best thickness, and does it depend on the lifetime? | Response | Set **Compare at different values of**. A table lists the best value for each case. |
| Do two inputs have to be chosen together? | Interactions | The map. The text says how much of the variation needs both. |
| Which film is best? | Materials | The crossing points: below and above them a different film leads |
| Why is one film better? | Materials | The split of the PCE difference into Voc, Jsc and FF |
| Which design stays good if the lifetime is unknown? | Reliability | *Which design stays good when the unknown inputs vary?* |

Every figure has **How to read this** and **Download** (data as CSV, figure as PNG with 300 dpi or SVG). The text under *In this study* states numbers from the model. *Possible physical reading* is an interpretation.

## 3. Check a configuration in SCAPS

1. In any view, open **Inspect and export**, or press **Add to SCAPS collection**.
2. Download the package. It contains the `.def` file, the `.abs` file, a script, all inputs and predictions, and `README_SCAPS.txt`.
3. Copy its folders `def`, `absorption` and `script` into your SCAPS 3.3.09 folder, where folders with the same names exist. Do not rename the files.
4. Load the `.def` file with *Set problem*, then *load*. Use 300 K and the AM1.5G 1 sun spectrum.
5. Do not add a transmission filter. The front transmission is already in the file.
6. Compare the result with `predictions.csv`.

**Copy the `.abs` file before you load the `.def` file.** SCAPS looks for it only in its own folder `absorption`. If it is missing, SCAPS shows *absorption set to internal SCAPS model* and continues with another absorption. The result looks normal but is wrong.

Each package is checked for structure only. One was also run in SCAPS on 2 January 2027 and worked.

A mean curve, a percentile or a map average has no single cell behind it. In those views the application offers a real configuration that contributes to it.

## 4. What the numbers do not say

- A prediction stands for a SCAPS simulation, not for a measured cell. No cell was fabricated.
- The interval covers the difference between model and SCAPS. It does not cover wrong assumptions about lifetime, doping or contacts.
- Importance and correlation are not proof of a physical cause, and they depend on the ranges you enter.
- *Best* means best of the evaluated candidates.
- If two films differ by less than 0.23 points of PCE, the model cannot separate them.
