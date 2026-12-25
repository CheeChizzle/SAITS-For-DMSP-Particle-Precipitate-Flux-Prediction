"""Load, clean and split the AI-ready DMSP table."""
import subprocess

import numpy as np
import pandas as pd

from . import config as C


def flux_to_log(flux):
    """Raw flux [eV/cm2/s/ster] -> log10 flux [eV/cm2/s]. The factor pi removes the steradian."""
    return np.log10(np.maximum(np.asarray(flux, dtype="float64") * np.pi, C.FLUX_FLOOR))


def download_csv():
    """Download the raw CSV from Zenodo to Colab's temporary disk, and return its path.

    A finished download is reused. An interrupted one resumes where it stopped.
    """
    path = C.RAW_CSV
    size = path.stat().st_size if path.exists() else 0
    if size < C.ZENODO_BYTES:
        print(f"Downloading 3.3 GB from Zenodo to {path} ...")
        subprocess.run(["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-o", str(path), C.ZENODO_URL], check=True)
        size = path.stat().st_size
    if size != C.ZENODO_BYTES:
        raise OSError(f"{path} has {size:,} bytes, expected {C.ZENODO_BYTES:,}. Delete it and try again.")
    return path


def read_clean(path, chunk_rows=100_000):
    """Read and clean the CSV in chunks, so the full raw table is never in memory.

    Returns (cleaned table, counts of the raw rows).
    """
    columns = pd.read_csv(path, nrows=0).columns
    dtypes = {c: "float32" for c in columns if c != "Datetimes"}
    parts, counts = [], {"raw rows": 0, "rows with NaN": 0, "zero-flux rows": 0}
    for chunk in pd.read_csv(path, dtype=dtypes, chunksize=chunk_rows):
        counts["raw rows"] += len(chunk)
        counts["rows with NaN"] += int(chunk.isna().any(axis=1).sum())
        counts["zero-flux rows"] += int((chunk[C.FLUX] == 0).sum())
        parts.append(clean(chunk))
    df = pd.concat(parts, ignore_index=True)
    del parts
    return tidy(df), counts


def clean(df):
    """Parse times, drop NaNs and outliers, and add the log target."""
    df = df.dropna()
    df = df[df[C.FLUX] < C.OUTLIER_FLUX].copy()
    df = df.assign(**{"Datetimes": pd.to_datetime(df["Datetimes"]),
                      "ID_SC": df["ID_SC"].astype("int16"),
                      C.LOG_FLUX: flux_to_log(df[C.FLUX]).astype("float32")})
    return tidy(df)


def tidy(df):
    """Sort by satellite and time, and drop repeated minutes."""
    return (df.drop_duplicates(["ID_SC", "Datetimes"])
              .sort_values(["ID_SC", "Datetimes"], ignore_index=True))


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
