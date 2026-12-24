"""Turn DMSP rows into fixed-length windows for SAITS, and hide values to score it."""
import numpy as np
import pandas as pd

from . import config as C


def make_windows(df, features=None, seq_len=C.SEQ_LEN, stride=None, min_observed=0.3):
    """Return (X, times, satellites); X has shape (n_windows, seq_len, n_features).

    Each satellite is handled separately and put on a regular 1-minute grid. Minutes with no
    data become NaN, so a window always covers `seq_len` real minutes. Windows with less than
    `min_observed` of the target present are skipped.
    """
    features = list(features or C.SAITS_FEATURES)
    stride = stride or seq_len
    X, times, sats = [], [], []
    for sat, group in df.groupby("ID_SC"):
        group = group.set_index("Datetimes").sort_index()
        # Cut at long gaps so that years without data are not filled with NaN rows.
        segment = (group.index.to_series().diff() > pd.Timedelta(C.CADENCE) * seq_len).cumsum()
        for _, part in group.groupby(segment.values):
            grid = part[features].asfreq(C.CADENCE)
            values = grid.to_numpy("float32")
            for i in range(0, len(grid) - seq_len + 1, stride):
                window = values[i:i + seq_len]
                if np.isfinite(window[:, 0]).mean() >= min_observed:
                    X.append(window)
                    times.append(grid.index[i])
                    sats.append(sat)
    if not X:
        return np.empty((0, seq_len, len(features)), "float32"), np.array([], "datetime64[ns]"), np.array([])
    return np.stack(X), np.array(times, "datetime64[ns]"), np.array(sats)


class Scaler:
    """NaN-aware standardisation. Fit on training windows only, then reuse everywhere."""

    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1]).astype("float64")
        self.mean, self.std = np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-8
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).astype("float32")

    def inverse_target(self, y):
        """Undo the scaling for the target (feature 0)."""
        return y * self.std[0] + self.mean[0]


def hide_block(X, length, seed=C.SEED):
    """Imputation test: hide the target for one random run of `length` minutes per window."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, X.shape[1] - length + 1, len(X))
    steps = np.arange(X.shape[1])
    return _hide(X, (steps >= starts[:, None]) & (steps < starts[:, None] + length))


def hide_tail(X, length):
    """Forecast-style test: hide the target for the last `length` minutes of each window."""
    where = np.zeros(X.shape[:2], bool)
    where[:, -length:] = True
    return _hide(X, where)


def _hide(X, where):
    """Return (X with hidden targets, mask of hidden values whose truth is known)."""
    hidden = X.copy()
    hidden[..., 0][where] = np.nan
    return hidden, where & np.isfinite(X[..., 0])
