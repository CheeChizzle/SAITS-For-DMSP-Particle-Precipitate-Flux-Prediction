# Milestones

Planned for a single Colab T4. Finishing 1-3 gives a complete, defensible project. 4 and 5 make it stronger.

## 1. Get real numbers for every model

- [x] Run notebooks 01-06 in order on the real data
- [x] In 01, check the gap table: median 1 minute, but at least 1% of gaps are longer than a 96-minute window
- [x] In 06, check "rows used" before training. If it is well below 70%, lower `MIN_OBSERVED` in `dmsp/config.py`
- [x] In 04, check that observed and predicted percentiles cover a similar range
- [x] Commit `results/scores.csv` to the repository

**Done when** `scores.csv` has rows for climatology, random forest, PrecipNet and SAITS.

**Result:** SAITS beat climatology and interpolation but lost to the random forest on all three tasks (2014: RMSE 0.78-0.81 against 0.73-0.77). See [PROGRESS.md](PROGRESS.md).

## 2. Answer the main question: does SAITS help?

The random forest already knows position and drivers. SAITS only adds value if the *surrounding flux* carries extra information, so "SAITS beats the random forest at gap filling" is the claim to test.

Run [07_saits_vs_forest](../notebooks/07_saits_vs_forest.ipynb), which:

- [x] checks whether nearby flux helps at all, using a simple correction to the forest
- [x] changes SAITS one thing at a time (what it practises on, loss, inputs, width), and chooses using **validation (2013) only**
- [x] trains the finalists with 3 seeds and compares them with the forest, with 95% intervals

**Done when** you can state the RMSE difference with its spread. A clear "no" is also a publishable result.

## 3. Find out how far ahead flux can be predicted

Month-ahead, minute-level forecasting is not realistic: the drivers a month ahead are unknown, and flux along an orbit changes within minutes. A lead-time curve replaces it.

Run [08_forecast_lead_time](../notebooks/08_forecast_lead_time.ipynb), which:

- [x] scores every lead time from 1 to 60 minutes, in 5-minute steps
- [x] does so twice: with drivers known (a best case) and with drivers hidden (a real forecast)
- [x] plots SAITS against the random forest, persistence, one orbit ago and climatology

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

- **Training cost:** notebook 06 took 18 seconds per epoch on Colab and stopped after 18 epochs. Notebook 07 trains up to 10 models and 08 trains 6, so expect a few hours in total. They can be split over several sessions.
- **Disconnects:** 07 and 08 save each finished model to Drive and skip it next time. Only the model being trained is lost. Notebook 06 saves at the end only.
- **GPU out of memory:** lower `batch` in the call to `train`, then restart the runtime, because the memory often stays occupied.
- **RAM:** notebook 01 reads the CSV in chunks and should need roughly 4-5 GB, so standard RAM is enough. If a runtime crashes, note which cell was running before moving to a larger one.
