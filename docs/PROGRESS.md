# Where the project stands

## Milestone 1: first valid results

RMSE in log10 flux on test data the models never saw (lower is better). From [results/scores.csv](../results/scores.csv).

**Predicting flux from position and drivers at the same minute**

| Model | 2014 | F16 in 2010 |
|---|---|---|
| PrecipNet (published) | not a fair test | **0.758** |
| Random forest | **0.771** | 0.865 |
| Climatology | 0.887 | 1.062 |

**Filling hidden minutes**

| Task | SAITS | Random forest | Climatology | Interpolation |
|---|---|---|---|---|
| Fill 10 min, 2014 | 0.789 | **0.769** | 0.887 | 1.503 |
| Fill 20 min, 2014 | 0.812 | **0.775** | 0.890 | 1.680 |
| Forecast 15 min, 2014 | 0.782 | **0.734** | 0.845 | 1.676 |
| Fill 10 min, F16 in 2010 | 0.949 | **0.876** | 1.061 | 1.834 |
| Fill 20 min, F16 in 2010 | 0.979 | **0.874** | 1.064 | 2.040 |
| Forecast 15 min, F16 in 2010 | 0.985 | **0.858** | 1.064 | 2.021 |

- SAITS clearly beats climatology and interpolation, but the random forest beats SAITS everywhere.
- Giving the forest the satellite ID cut its F16 error from 0.966 to 0.865, so satellites differ systematically.
- This was one SAITS run. It was trained on absolute error, with 7 inputs to the forest's 25, and mostly practised on something other than flux gaps. Notebook 07 tests whether that explains the result.

# The original notebook

Based on the code and saved outputs in the [original notebook](../archive/Solar_SURF_DSMP_original.ipynb). Cell numbers count from 0 in that file.

**In short:** the data, visualizations and model setup worked, but no model had a valid score. SAITS was trained once but never evaluated, and the two saved PrecipNet scores come from faulty comparisons.

## What was done

| Part | Status | Evidence |
|---|---|---|
| Load the DMSP dataset (1,945,887 rows, 1987-2014) | Done | cells 12-15 |
| Explore flux against time, MLT, latitude, AE and hour | Done | cells 62-69 |
| OVATION Prime map, animation and auroral boundaries (31 Jan 2017) | Done | cells 58-61 |
| Load and run pretrained PrecipNet | Runs, but the scores are invalid | cells 19-26, 73-76 |
| Random forest, month-ahead forecast | **Not in the notebook** (only the import) | cell 7 |
| Train SAITS on flux, AE, Bz, SymH | Trained: 4 epochs, 134,768 parameters, about 17 min per epoch, training loss 0.0875 to 0.0566 | cells 29-33 |
| Evaluate SAITS | **Never completed**: loading errors, then GPU out of memory | cells 39-44 |

## Problems found

These change what the earlier results mean. All are addressed in the new notebooks.

**PrecipNet**
1. MSE = 36.2 (cell 26) compares predictions with `ID_SC`, the satellite number, not with flux.
2. MSE = 5.4 × 10²³ (cell 76) compares log10 predictions with linear flux. It says nothing about PrecipNet's skill.

**SAITS**

3. **Windows were not 48 hours.** They were 48 consecutive rows. Rows are about a minute apart, and rows from different satellites are interleaved, so one window can jump between satellites.
4. **The forecast had no input.** Flux, AE, Bz and SymH were all hidden from November 2014 on, so windows inside that period were completely empty.
5. **The target was linear flux.** It spans many orders of magnitude, so a low average error mostly means predicting "near the mean".
6. **Train and test were scaled separately**, so the model saw different units in each.
7. **There was no validation set.** The falling loss is a training loss, not evidence of predictive skill.
8. **Memory ran out** because all 1.95 million overlapping windows went to the GPU for scoring.

**Figures**

9. The latitude-MLT heatmap summed flux, so it mixed flux with how often satellites passed. It now shows the mean.
10. The boundary plot's axis said "Colatitude" but showed magnetic latitude.
11. The OVATION map showed only the wave aurora, not total flux.

**Notebook state:** several cells use variables that are commented out or defined later (`threshold_drop_val`, `X_train`, `y_val`), so it could not run from top to bottom.

## Abstract claims to revisit

- **Random forest baselines:** if you have that code elsewhere (another notebook or the remote machine), add it. If not, use the results from notebook 05.
- **"Results demonstrate the promise ... of advanced sequence models":** so far SAITS beats simple baselines but not a random forest. Reword this once notebooks 07 and 08 have run.
- **"Computational resource limitations constrained large-scale experiments":** much of the cost came from near-duplicate windows. The redesigned training set should fit easily on a T4.

## What the reorganization changed

- One 84-cell notebook became six, each with a single purpose, sharing code in `dmsp/`.
- The random forest and climatology baselines, the time-based splits, and the SAITS evaluation are **new**.
- PrecipNet's weights are now read directly from its file, because the newest Keras can no longer open it.
