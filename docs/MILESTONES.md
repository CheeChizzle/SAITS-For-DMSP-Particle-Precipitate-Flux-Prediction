# Milestones

Planned for a single Colab T4. Finishing 1-3 gives a complete, defensible project. 4 and 5 make it stronger.

## 1. Get real numbers for every model

- [x] Run notebooks 01-06 in order on the real data
- [x] In 01, check the gap table: median 1 minute, but at least 1% of gaps are longer than a 96-minute window
- [x] In 06, check "rows used" before training. If it is well below 70%, lower `MIN_OBSERVED` in `dmsp/config.py`
- [x] In 04, check that observed and predicted percentiles cover a similar range
- [x] Commit `results/scores.csv` to the repository

**Done when** `scores.csv` has rows for climatology, random forest, PrecipNet and SAITS.

## 2. Answer the main question: does SAITS help?

The random forest already knows position and drivers. SAITS only adds value if the *surrounding flux* carries extra information, so "SAITS beats the random forest at gap filling" is the claim to test.

- [ ] Compare SAITS with the random forest on all three tasks
- [ ] Repeat SAITS with 3 seeds and report mean and spread
- [ ] If it loses, try one change at a time and choose using **validation (2013) only**:
  - more inputs (vsw, By, AL, time-history columns), since the forest has 25 and SAITS has 7
  - hide 10-20 minute *blocks* during training; PyPOTS hides isolated points, which is easier than the test
  - `SEQ_LEN` of 48 or 192, or `d_model` of 128

**Done when** you can state the RMSE difference with its spread. A clear "no" is also a publishable result.

## 3. Find out how far ahead flux can be predicted

Month-ahead, minute-level forecasting is not realistic: the drivers a month ahead are unknown, and flux along an orbit changes within minutes. Replace it with a lead-time curve.

- [ ] Score 5, 15, 30 and 60 minutes ahead with `windows.hide_tail`
- [ ] Run it twice: with drivers known (the current setup, a best case) and with drivers hidden too (a real forecast)
- [ ] Plot RMSE against lead time for SAITS, persistence and climatology

**Done when** you can say "SAITS beats climatology up to N minutes ahead".

## 4. Test quiet and active conditions

This was one of the open questions in your original notes.

- [ ] Report RMSE by AE level for every model (`evaluate.metrics_by_activity`)
- [ ] Pick 2-3 storms in the test years using SymH, and plot observed against predicted flux
- [ ] Check bias at high flux. Models trained on squared error usually underpredict the extremes that matter most

## 5. Write it up

- [ ] Update the abstract using "Abstract claims to revisit" in [PROGRESS.md](PROGRESS.md)
- [ ] One results table, one lead-time figure, one storm case
- [ ] Limitations: AE, Bz and SymH are observed values, and F16 in 2010 is a favourable test for PrecipNet because other satellites from 2010 were in its training data

## Optional extensions

- Predict quantiles with gradient boosting to give uncertainty ranges
- Compare OVATION Prime with DMSP along the satellite tracks
- Try another PyPOTS model on the same windows

## Working within Colab limits

- **Training cost (estimate):** the original run did about 60 steps per second. The new windows need far fewer steps per epoch, so expect an epoch to take well under a minute. Confirm this on the first run.
- **Disconnects:** SAITS saves to Drive only after training finishes, and later runs reuse that file. Set `RETRAIN = True` after changing the model or its data.
- **GPU out of memory:** lower `BATCH`, or `chunk` in `saits_fill`. Restart the runtime after an out-of-memory error, because the memory often stays occupied.
- **RAM:** notebook 01 reads the CSV in chunks and should need roughly 4-5 GB, so standard RAM is enough. If a runtime crashes, note which cell was running before moving to a larger one.
