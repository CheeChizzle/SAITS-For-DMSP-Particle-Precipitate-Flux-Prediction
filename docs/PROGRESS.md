# Where the project stands

Based on the code and saved outputs in the [original notebook](../archive/Solar_SURF_DSMP_original.ipynb). Cell numbers count from 0 in that file.

**In short:** the data, visualizations and model setup work. No model has a valid score yet. SAITS was trained once but never evaluated, and the two saved PrecipNet scores come from faulty comparisons.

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
- **"Results demonstrate the promise ... of advanced sequence models":** there is no SAITS result to support this yet. Notebook 06 will provide one.
- **"Computational resource limitations constrained large-scale experiments":** much of the cost came from near-duplicate windows. The redesigned training set should fit easily on a T4.

## What the reorganization changed

- One 84-cell notebook became six, each with a single purpose, sharing code in `dmsp/`.
- The random forest and climatology baselines, the time-based splits, and the SAITS evaluation are **new**.
- PrecipNet's weights are now read directly from its file, because the newest Keras can no longer open it.
- Notebooks 01, 02, 04, 05 and 06 were tested on synthetic data, and 03 on live NASA data. None has been run in Colab or on the real DMSP file, so there are **no real scores yet**.
