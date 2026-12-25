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


def activity_level(ae):
    """Label each AE value [nT] as quiet, moderate or active."""
    return pd.cut(np.asarray(ae), C.ACTIVITY_BINS, labels=C.ACTIVITY_LEVELS, include_lowest=True)


def metrics_by_activity(obs, pred, ae):
    """Score quiet, moderate and active conditions separately, using the AE index [nT]."""
    labels = activity_level(ae)
    obs, pred = np.asarray(obs), np.asarray(pred)
    return pd.DataFrame({k: metrics(obs[labels == k], pred[labels == k])
                         for k in labels.categories if (labels == k).any()}).T


def high_flux_scores(obs, pred, threshold=C.HIGH_FLUX):
    """How well a model captures strong precipitation. All inputs are log10 flux.

    hit rate: share of the observed high-flux minutes that were predicted to be high.
    false alarms: share of the predicted high-flux minutes that were not high.
    energy ratio: total predicted energy / total observed energy, which the largest fluxes dominate.
    p99 gap: predicted minus observed 99th percentile; negative means the extremes are too weak.
    """
    obs, pred = np.asarray(obs, "float64"), np.asarray(pred, "float64")
    high, called = obs > threshold, pred > threshold
    both = (high & called).sum()
    return {"n_high": int(high.sum()),
            "bias_high": (pred - obs)[high].mean() if high.any() else np.nan,
            "hit_rate": both / high.sum() if high.any() else np.nan,
            "false_alarms": 1 - both / called.sum() if called.any() else np.nan,
            "energy_ratio": (10 ** pred).sum() / (10 ** obs).sum(),
            "p99_gap": np.percentile(pred, 99) - np.percentile(obs, 99)}


def find_storms(times, symh, n, threshold=-50, days_apart=3):
    """Times of the `n` deepest SymH minima [nT] below `threshold`, at least `days_apart` days apart.

    Storms are chosen from SymH alone, never from model errors, so the choice cannot flatter a model.
    """
    lowest = pd.Series(np.asarray(symh), index=pd.DatetimeIndex(times)).sort_values()
    chosen = []
    for t in lowest[lowest < threshold].index:
        if len(chosen) == n:
            break
        if all(abs(t - c) >= pd.Timedelta(days=days_apart) for c in chosen):
            chosen.append(t)
    return chosen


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


def one_orbit_ago(X, period=101):
    """Predict the flux seen one orbit earlier, using the nearest minute within 2; NaN if there is none."""
    y, out = X[..., 0], np.full(X.shape[:2], np.nan)
    for shift in (period + 2, period - 2, period + 1, period - 1, period):
        earlier = np.full_like(out, np.nan)
        earlier[:, shift:] = y[:, :-shift]
        out = np.where(np.isfinite(earlier), earlier, out)
    return out


def compare(obs, preds, reference, days, n_boot=2000, min_effect=0.005, seed=C.SEED):
    """RMSE of a model minus RMSE of a reference on the same minutes. Negative: the model is better.

    `preds` holds one prediction per training seed. `reference` is one prediction, or a list with
    one per seed. The 95% interval resamples whole days,
    because errors within a day are related and treating minutes as independent would make the
    interval far too narrow. A verdict needs an interval that excludes zero, seeds that all agree,
    and a difference of at least `min_effect`, so that trivial differences are not called wins.
    """
    preds = [np.asarray(p, "float64") for p in preds]
    obs = np.asarray(obs, "float64")
    references = [np.asarray(r, "float64") for r in (reference if isinstance(reference, list) else [reference])]
    _, day = np.unique(np.asarray(days, "datetime64[D]"), return_inverse=True)
    count = np.bincount(day)
    sse = np.array([np.bincount(day, (p - obs) ** 2) for p in preds])
    sse_ref = np.array([np.bincount(day, (r - obs) ** 2) for r in references])

    per_seed = np.sqrt(sse.sum(1) / count.sum())
    per_ref = np.sqrt(sse_ref.sum(1) / count.sum())
    draws = np.random.default_rng(seed).multinomial(len(count), np.full(len(count), 1 / len(count)), n_boot)
    total = draws @ count
    boot = (np.sqrt((draws @ sse.T) / total[:, None]).mean(1)
            - np.sqrt((draws @ sse_ref.T) / total[:, None]).mean(1))
    low, high = np.percentile(boot, [2.5, 97.5])
    diff = per_seed.mean() - per_ref.mean()
    if high < 0 and per_seed.max() < per_ref.min() and diff <= -min_effect:
        verdict = "better"
    elif low > 0 and per_seed.min() > per_ref.max() and diff >= min_effect:
        verdict = "worse"
    else:
        verdict = "no clear difference"
    return {"n": len(obs), "RMSE": per_seed.mean(), "seed_sd": per_seed.std(ddof=1) if len(preds) > 1 else np.nan,
            "RMSE_reference": per_ref.mean(), "difference": diff, "low": low, "high": high, "verdict": verdict}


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
