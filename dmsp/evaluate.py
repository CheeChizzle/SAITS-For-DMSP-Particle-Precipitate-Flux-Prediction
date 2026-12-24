"""Metrics, simple reference models, and the shared results table."""
import numpy as np
import pandas as pd

from . import config as C


def metrics(obs, pred):
    """Errors in log10 flux: RMSE = 0.3 means typically wrong by a factor of about 2."""
    obs, pred = np.asarray(obs, "float64").ravel(), np.asarray(pred, "float64").ravel()
    if obs.shape != pred.shape:
        raise ValueError(f"shape mismatch: {obs.shape} vs {pred.shape}")
    ok = np.isfinite(obs) & np.isfinite(pred)
    obs, pred = obs[ok], pred[ok]
    err = pred - obs
    return {"n": len(obs), "MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "bias": err.mean(), "R2": 1 - (err ** 2).sum() / ((obs - obs.mean()) ** 2).sum()}


def metrics_by_activity(obs, pred, ae, bins=(0, 100, 300, np.inf)):
    """Score quiet, moderate and active conditions separately, using the AE index [nT]."""
    labels = pd.cut(np.asarray(ae), bins, labels=["quiet", "moderate", "active"], include_lowest=True)
    obs, pred = np.asarray(obs), np.asarray(pred)
    return pd.DataFrame({k: metrics(obs[labels == k], pred[labels == k])
                         for k in labels.categories if (labels == k).any()}).T


class Climatology:
    """Mean log flux per magnetic latitude (1 deg) x local time (1 h) bin. The model to beat."""

    lat_edges, mlt_edges = np.arange(40, 91), np.arange(0, 25)

    def _bins(self, lat, mlt):
        lat, mlt = np.nan_to_num(np.abs(lat), nan=40), np.nan_to_num(mlt)
        i = np.clip(np.digitize(lat, self.lat_edges) - 1, 0, len(self.lat_edges) - 2)
        return i, np.clip(np.digitize(np.mod(mlt, 24), self.mlt_edges) - 1, 0, 23)

    def fit(self, lat, mlt, y):
        shape = (len(self.lat_edges) - 1, 24)
        total, count = np.zeros(shape), np.zeros(shape)
        idx = self._bins(lat, mlt)
        np.add.at(total, idx, y)
        np.add.at(count, idx, 1)
        self.table = np.where(count > 0, total / np.maximum(count, 1), np.mean(y))
        return self

    def predict(self, lat, mlt):
        return self.table[self._bins(lat, mlt)]


def mlt_from_cyclic(sin_mlt, cos_mlt):
    """Recover magnetic local time [hours] from its sine and cosine."""
    return np.mod(np.arctan2(sin_mlt, cos_mlt) * 24 / (2 * np.pi), 24)


def interpolate(X):
    """Fill the target linearly in time within each window, holding the ends constant."""
    out, steps = np.empty(X.shape[:2]), np.arange(X.shape[1])
    for k, y in enumerate(X[..., 0]):
        ok = np.isfinite(y)
        out[k] = np.interp(steps, steps[ok], y[ok]) if ok.any() else np.nan
    return out


def save_result(model, task, dataset, scores):
    """Add or replace one row of results/scores.csv, so every notebook reports to one table."""
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.RESULTS_DIR / "scores.csv"
    row = pd.DataFrame([{"model": model, "task": task, "dataset": dataset, **scores}])
    if path.exists():
        old = pd.read_csv(path)
        same = (old["model"] == model) & (old["task"] == task) & (old["dataset"] == dataset)
        row = pd.concat([old[~same], row], ignore_index=True)
    row.to_csv(path, index=False)
    return row
