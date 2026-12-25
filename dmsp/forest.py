"""The random forest as a reference model and as an input to SAITS."""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from . import config as C

FOREST = "forest"      # name of the column that holds the forest's prediction


def add_forest_column(df, rebuild=False, train_rows=200_000):
    """Add the forest's prediction for every row.

    Validation and test rows use the forest from notebook 05. Training rows must not be
    predicted by a forest that has seen them, or SAITS would learn to trust it too much. So two
    extra forests are fitted, each on alternate 27-day blocks (one solar rotation), and each
    predicts the blocks it has not seen.
    """
    path = C.MODELS_DIR / "random_forest.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run notebooks/05_baselines.ipynb first.")
    cache = C.WORK_DIR / "forest_column.parquet"
    if cache.exists() and not rebuild and cache.stat().st_mtime > max(path.stat().st_mtime, C.PARQUET.stat().st_mtime):
        saved = pd.read_parquet(cache)[FOREST].to_numpy()
        if len(saved) == len(df):
            return df.assign(**{FOREST: saved})

    forest = joblib.load(path)
    X, y = df[C.RF_FEATURES].to_numpy("float32"), df[C.LOG_FLUX].to_numpy()
    year = df["Datetimes"].dt.year.to_numpy()
    block = df["Datetimes"].to_numpy("datetime64[D]").astype(int) // 27
    is_train = (year <= C.TRAIN_END_YEAR) & (year != C.PRECIPNET_YEAR)
    pred = np.empty(len(df), "float32")
    pred[~is_train] = forest.predict(X[~is_train])
    rng = np.random.default_rng(C.SEED)
    for half in (0, 1):
        fit_rows = np.flatnonzero(is_train & (block % 2 != half))
        fit_rows = rng.choice(fit_rows, min(train_rows, len(fit_rows)), replace=False)
        target = is_train & (block % 2 == half)
        pred[target] = clone(forest).fit(X[fit_rows], y[fit_rows]).predict(X[target])
    pd.DataFrame({FOREST: pred}).to_parquet(cache)
    return df.assign(**{FOREST: pred})


def nearby_correction(visible_flux, forest, reach, caution):
    """Shift the forest's prediction by its recent errors on the flux that is visible nearby.

    Each visible minute counts exp(-distance / reach). A larger `caution` means smaller shifts.
    This is the simplest way to use surrounding flux, so it shows whether that flux helps at all.
    """
    error = visible_flux - forest
    seen = np.isfinite(error)
    steps = np.arange(error.shape[1])
    weight = np.exp(-np.abs(steps[:, None] - steps) / reach)
    return forest + (np.where(seen, error, 0) @ weight) / (seen @ weight + caution)


def tune_nearby_correction(cases):
    """Choose reach and caution on validation data: a list of (visible flux, forest, mask, truth)."""
    def score(reach, caution):
        return np.mean([np.sqrt(np.mean((nearby_correction(v, f, reach, caution)[m] - y[m]) ** 2))
                        for v, f, m, y in cases])
    grid = [(r, c) for r in (1, 2, 5, 10, 20, 50, 100) for c in (0.3, 1, 3, 10, 30)]
    return min(grid, key=lambda g: score(*g))
