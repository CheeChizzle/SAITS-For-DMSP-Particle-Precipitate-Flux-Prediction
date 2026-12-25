# SAITS for DMSP Particle Precipitation

Predicting high-latitude **electron energy flux** measured by the Defense Meteorological Satellite Program (DMSP) satellites. The project compares SAITS, a self-attention model for time series with gaps, against climatology, a random forest, PrecipNet and OVATION Prime.

- **[Where the project stands](docs/PROGRESS.md)**: what has been done, what the results mean, and known problems
- **[Milestones](docs/MILESTONES.md)**: what to do next on a Colab T4

## Notebooks

Run them in order in Google Colab. Each one starts with a setup cell that mounts Drive and fetches this repository.

| Notebook | Purpose | Runtime |
|---|---|---|
| [01_prepare_data](notebooks/01_prepare_data.ipynb) | Clean the raw CSV once and save it as Parquet | CPU |
| [02_explore_data](notebooks/02_explore_data.ipynb) | Flux by location, time and geomagnetic activity | CPU |
| [03_ovation_prime](notebooks/03_ovation_prime.ipynb) | OVATION Prime maps and auroral boundaries (standalone) | CPU |
| [04_precipnet_benchmark](notebooks/04_precipnet_benchmark.ipynb) | Score the published PrecipNet model | CPU |
| [05_baselines](notebooks/05_baselines.ipynb) | Climatology and random forest | CPU |
| [06_saits](notebooks/06_saits.ipynb) | Train SAITS and score it on hidden flux | T4 GPU |
| [07_saits_vs_forest](notebooks/07_saits_vs_forest.ipynb) | Milestone 2: can a better-trained SAITS beat the forest? | T4 GPU |
| [08_forecast_lead_time](notebooks/08_forecast_lead_time.ipynb) | Milestone 3: error against minutes ahead | T4 GPU |
| [09_quiet_and_active](notebooks/09_quiet_and_active.ipynb) | Milestone 4: quiet and active conditions, high flux, and three storms | CPU |
| [10_why_saits_wins](notebooks/10_why_saits_wins.ipynb) | Which difference between SAITS and the forest gives the gain | T4 GPU |

Only 06-08 and 10 need a GPU, so use a CPU runtime for the rest to save your GPU allowance.

## Setup

1. Open `01_prepare_data` in Colab and run all cells. It downloads the [AI-ready DMSP dataset](https://zenodo.org/records/4281122) (3.3 GB) from Zenodo, so any Google account works.
2. Continue with the others. Cleaned data, models and `results/scores.csv` are saved in `MyDrive/dmsp_saits/`, so they survive a disconnect.

Colab gets the shared code from GitHub, so **push changes to `dmsp/` before using them in Colab**.

## Layout

```
notebooks/   the workflow, one task per notebook
dmsp/        shared code: config (paths, splits), data, windows, evaluate, plots, forest, saits, precipnet, network
results/     score tables and figures copied from Drive
docs/        progress summary and milestones
tests/       quick checks of dmsp/ (python -m pytest tests)
archive/     the original single notebook, unchanged, with its saved outputs
```

## Conventions

- **Target:** `log_flux` = log10(π × flux), in log10(eV/cm²/s), the same target as PrecipNet. An RMSE of 0.3 means errors of about a factor of 2.
- **Splits:** train up to 2012 without 2010, validate on 2013, test on 2014. F16 in 2010 is a second test set, because it is the only data PrecipNet was not trained on.

## Credits

Data and PrecipNet: McGranaghan et al. ([data](http://doi.org/10.5281/zenodo.4281122), [paper](https://arxiv.org/abs/2011.10117), [code](https://github.com/rmcgranaghan/precipNet)). OVATION Prime in Python: [OvationPyme](https://github.com/lkilcommons/OvationPyme). SAITS: [PyPOTS](https://github.com/WenjieDu/PyPOTS).
