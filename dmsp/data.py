"""Load, clean and split the AI-ready DMSP table."""
import numpy as np
import pandas as pd

from . import config as C


def flux_to_log(flux):
    """Raw flux [eV/cm2/s/ster] -> log10 flux [eV/cm2/s]. The factor pi removes the steradian."""
    return np.log10(np.maximum(np.asarray(flux, dtype="float64") * np.pi, C.FLUX_FLOOR))


def read_raw(path=C.RAW_CSV):
    """Read the original CSV as float32, which halves its memory use on Colab."""
    columns = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, dtype={c: "float32" for c in columns if c != "Datetimes"})


def clean(df):
    """Parse times, drop NaNs and outliers, and add the log target."""
    df = df.dropna()
    df = df[df[C.FLUX] < C.OUTLIER_FLUX]
    df = df.assign(**{"Datetimes": pd.to_datetime(df["Datetimes"]),
                      "ID_SC": df["ID_SC"].astype("int16"),
                      C.LOG_FLUX: flux_to_log(df[C.FLUX]).astype("float32")})
    return (df.drop_duplicates(["ID_SC", "Datetimes"])
              .sort_values(["ID_SC", "Datetimes"]).reset_index(drop=True))


def load(columns=None):
    """Read the cleaned table written by notebook 01."""
    if not C.PARQUET.exists():
        raise FileNotFoundError(f"{C.PARQUET} not found: run notebooks/01_prepare_data.ipynb first.")
    return pd.read_parquet(C.PARQUET, columns=columns)


def split(df):
    """Split by time, so neighbouring minutes never straddle train and test."""
    year = df["Datetimes"].dt.year
    return {
        "train": df[(year <= C.TRAIN_END_YEAR) & (year != C.PRECIPNET_YEAR)],
        "val": df[year == C.VAL_YEAR],
        "test_f16_2010": df[(year == C.PRECIPNET_YEAR) & (df["ID_SC"] == C.PRECIPNET_SAT)],
        "test_2014": df[year == C.TEST_YEAR],
    }
