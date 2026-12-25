"""Turn DMSP rows into fixed-length windows for SAITS, and hide values to score it."""
import numpy as np
import pandas as pd

from . import config as C


def make_windows(df, features=None, seq_len=C.SEQ_LEN, stride=None, min_observed=C.MIN_OBSERVED):
    """Return (X, times, satellites); X has shape (n_windows, seq_len, n_features).

    Each satellite is handled separately and put on a regular 1-minute grid. Minutes with no
    data become NaN, so a window always covers `seq_len` real minutes. Data is cut at gaps
    longer than a window, and the end of each stretch is padded with NaN so that short
    stretches and leftover minutes are kept. Windows with less than `min_observed` of the
    target (the first feature) present are skipped; use `coverage` to see what that costs.
    """
    features = list(features or C.SAITS_FEATURES)
    stride = stride or seq_len
    X, times, sats = [], [], []
    for sat, group in df.groupby("ID_SC"):
        group = group.set_index("Datetimes").sort_index()
        stretch = (group.index.to_series().diff() > pd.Timedelta(C.CADENCE) * seq_len).cumsum()
        for _, part in group.groupby(stretch.values):
            grid = part[features].asfreq(C.CADENCE)
            n_windows = int(np.ceil(max(len(grid) - seq_len, 0) / stride)) + 1
            values = np.full(((n_windows - 1) * stride + seq_len, len(features)), np.nan, "float32")
            values[:len(grid)] = grid.to_numpy("float32")
            for i in range(0, n_windows * stride, stride):
                window = values[i:i + seq_len]
                if np.isfinite(window[:, 0]).mean() >= min_observed:
                    X.append(window)
                    times.append(grid.index[0] + i * pd.Timedelta(C.CADENCE))
                    sats.append(sat)
    if not X:
        return np.empty((0, seq_len, len(features)), "float32"), np.array([], "datetime64[ns]"), np.array([])
    return np.stack(X), np.array(times, "datetime64[ns]"), np.array(sats)


def coverage(df, times, sats, seq_len=C.SEQ_LEN):
    """Share of the rows in `df` that fall inside at least one window."""
    length, covered = np.timedelta64(seq_len, "m"), 0
    for sat, group in df.groupby("ID_SC"):
        starts, rows = np.sort(times[sats == sat]), group["Datetimes"].to_numpy()
        if len(starts):
            latest = np.searchsorted(starts, rows, side="right") - 1
            covered += ((latest >= 0) & (rows < starts[latest] + length)).sum()
    return covered / max(len(df), 1)


class Scaler:
    """NaN-aware standardisation. Fit on training windows only, then reuse everywhere."""

    def fit(self, X):
        # One feature at a time: a float64 copy of all training windows would take gigabytes.
        stats = [(np.nanmean(c), np.nanstd(c)) for c in (X[..., j].astype("float64") for j in range(X.shape[-1]))]
        self.mean, self.std = np.array([m for m, _ in stats]), np.array([s for _, s in stats]) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mean.astype("float32")) / self.std.astype("float32")

    def inverse_target(self, y):
        """Undo the scaling for the target (feature 0)."""
        return y * self.std[0] + self.mean[0]


def hide_block(X, length, seed=C.SEED):
    """Imputation test: hide the target for one random run of `length` minutes per window."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, X.shape[1] - length + 1, len(X))
    steps = np.arange(X.shape[1])
    return _hide(X, (steps >= starts[:, None]) & (steps < starts[:, None] + length))


def hide_each_block(X, length):
    """Hide consecutive blocks of `length` minutes in turn, so that every minute is predicted once.

    Yields (hidden X, mask) for each block. Each block is predicted from the rest of its window.
    """
    for start in range(0, X.shape[1], length):
        where = np.zeros(X.shape[:2], bool)
        where[:, start:start + length] = True
        yield _hide(X, where)


def minutes_to_nearest(visible):
    """For each minute of each window, the distance to the nearest True; infinity if there is none."""
    steps = np.arange(visible.shape[1])
    before = np.maximum.accumulate(np.where(visible, steps, -np.inf), axis=1)
    after = np.minimum.accumulate(np.where(visible, steps, np.inf)[:, ::-1], axis=1)[:, ::-1]
    return np.minimum(steps - before, after - steps)


def hide_tail(X, length, also=()):
    """Forecast-style test: hide the target for the last `length` minutes of each window.

    `also` lists the indices of other features to hide there, such as future drivers.
    """
    where = np.zeros(X.shape[:2], bool)
    where[:, -length:] = True
    hidden, mask = _hide(X, where)
    hidden[:, -length:, list(also)] = np.nan
    return hidden, mask


def freeze_tail(X, length, columns):
    """Replace `columns` in the last `length` minutes with their last value known before that."""
    out = X.copy()
    history = X[:, :-length]
    for j in columns:
        ok = np.isfinite(history[..., j])
        last = ok.shape[1] - 1 - ok[:, ::-1].argmax(axis=1)
        value = np.where(ok.any(axis=1), history[np.arange(len(X)), last, j], np.nan)
        out[:, -length:, j] = value[:, None]
    return out


def _hide(X, where):
    """Return (X with hidden targets, mask of hidden values whose truth is known).

    Windows that would be left with no visible target are not used for scoring.
    """
    observed = np.isfinite(X[..., 0])
    where = where & (observed & ~where).any(axis=1, keepdims=True)
    hidden = X.copy()
    hidden[..., 0][where] = np.nan
    return hidden, where & observed
