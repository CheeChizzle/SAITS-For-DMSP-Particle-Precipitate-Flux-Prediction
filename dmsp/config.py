"""Every path, constant and split used by more than one notebook."""
import os
from pathlib import Path

import numpy as np

# ---- Paths -----------------------------------------------------------------
# Defaults are for Colab + Google Drive. Set the environment variables to run elsewhere.
ZENODO_URL = "https://zenodo.org/records/4281122/files/AI_Ready_DMSP_Data.csv"
ZENODO_BYTES = 3_347_570_527
RAW_CSV = Path(os.environ.get("DMSP_CSV", "/content/AI_Ready_DMSP_Data.csv"))   # Colab's own disk
WORK_DIR = Path(os.environ.get("DMSP_WORK_DIR", "/content/drive/MyDrive/dmsp_saits"))
PARQUET = WORK_DIR / "dmsp_clean.parquet"
RESULTS_DIR = WORK_DIR / "results"
MODELS_DIR = WORK_DIR / "models"

# ---- Target ----------------------------------------------------------------
FLUX = "ELE_TOTAL_ENERGY_FLUX"   # raw: eV / cm^2 / s / ster
LOG_FLUX = "log_flux"            # log10(eV / cm^2 / s), after multiplying by pi
OUTLIER_FLUX = 7.3673e13         # 99.995th percentile, printed by the original notebook
FLUX_FLOOR = 1e6                 # eV / cm^2 / s; stops zero flux becoming log10(0)
EV_TO_ERG = 1.60218e-12

# ---- Splits ----------------------------------------------------------------
# 2010 is held out completely. PrecipNet's authors withheld only F16 in 2010, so
# "test_f16_2010" is the one set on which PrecipNet can be compared fairly.
TRAIN_END_YEAR = 2012            # train: up to and including 2012, without 2010
VAL_YEAR = 2013
TEST_YEAR = 2014
PRECIPNET_YEAR, PRECIPNET_SAT = 2010, 16

# ---- SAITS windows ---------------------------------------------------------
CADENCE = "1min"
SEQ_LEN = 96                     # minutes; a little under one ~101-minute DMSP orbit
MIN_OBSERVED = 0.2               # skip windows with flux in less than this share of minutes
SAITS_FEATURES = [LOG_FLUX, "SC_AACGM_LAT", "sin_SC_AACGM_LTIME", "cos_SC_AACGM_LTIME",
                  "AE", "Bz", "SymH"]

# ---- Random forest ---------------------------------------------------------
# ID_SC matters: the quiet background level differs between satellites.
RF_FEATURES = ["ID_SC", "SC_AACGM_LAT", "sin_SC_AACGM_LTIME", "cos_SC_AACGM_LTIME", "sin_doy", "cos_doy",
               "sin_ut", "cos_ut", "F107", "Bz", "By", "Bx", "AE", "AL", "AU", "SymH", "PC",
               "vsw", "psw", "newell", "Bz_1hr", "AE_1hr", "vsw_1hr", "Bz_3hr", "AE_3hr"]

# Inputs that are known in advance (satellite, orbit position, date). Everything else is a
# geomagnetic or solar-wind driver, which a real forecast would not have for future minutes.
KNOWN_AHEAD = ["ID_SC", "SC_AACGM_LAT", "sin_SC_AACGM_LTIME", "cos_SC_AACGM_LTIME",
               "sin_doy", "cos_doy", "sin_ut", "cos_ut"]
DRIVERS = [f for f in RF_FEATURES if f not in KNOWN_AHEAD]

# ---- Forecasting (notebook 08) ---------------------------------------------
FORECAST_SEQ_LEN = 192           # 132 minutes of history: more than one full orbit
FORECAST_MINUTES = 60

# ---- Quiet and active conditions (notebook 09) -----------------------------
ACTIVITY_BINS = (0, 100, 300, np.inf)      # AE [nT]
ACTIVITY_LEVELS = ["quiet", "moderate", "active"]
HIGH_FLUX = np.log10(1 / EV_TO_ERG)        # 1 erg / cm^2 / s, as log10(eV / cm^2 / s): about 11.8

SEED = 0
