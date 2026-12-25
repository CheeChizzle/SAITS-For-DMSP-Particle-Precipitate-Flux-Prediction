"""Fast checks on a small synthetic table. Run with: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from dmsp import config as C, data, evaluate, windows

FEATURES = [C.LOG_FLUX, "SC_AACGM_LAT"]


def table(sat, start, minutes, level=10.0):
    return pd.DataFrame({"Datetimes": pd.date_range(start, periods=minutes, freq="1min"), "ID_SC": sat,
                         C.LOG_FLUX: level + np.arange(minutes) / 1000, "SC_AACGM_LAT": 60.0})


def test_clean_drops_bad_rows_and_converts_units():
    raw = pd.DataFrame({"Datetimes": ["2012-01-01 00:02", "2012-01-01 00:01", "2012-01-01 00:03", "2012-01-01 00:04"],
                        "ID_SC": 16.0, C.FLUX: [1e10 / np.pi, 0.0, 1e14, np.nan]})
    out = data.clean(raw)
    assert len(out) == 2 and out["Datetimes"].is_monotonic_increasing
    assert out[C.LOG_FLUX].tolist() == pytest.approx([np.log10(C.FLUX_FLOOR), 10.0])


def test_chunked_reading_matches_cleaning_everything_at_once(tmp_path):
    raw = pd.DataFrame({"Datetimes": pd.date_range("2012-01-01", periods=25, freq="1min").astype(str)[::-1],
                        "ID_SC": [16.0, 17.0] * 12 + [16.0], C.FLUX: np.linspace(1e8, 1e11, 25)})
    raw.loc[3, C.FLUX] = np.nan
    raw = pd.concat([raw, raw.iloc[:2]], ignore_index=True)      # repeated rows, in a different chunk
    raw.to_csv(tmp_path / "raw.csv", index=False)
    chunked, counts = data.read_clean(tmp_path / "raw.csv", chunk_rows=7)
    pd.testing.assert_frame_equal(chunked, data.read_clean(tmp_path / "raw.csv", chunk_rows=1000)[0])
    assert len(chunked) == 24 and counts["raw rows"] == 27 and counts["rows with NaN"] == 1


def test_download_reuses_a_complete_file_and_rejects_wrong_size(tmp_path, monkeypatch):
    path = tmp_path / "raw.csv"
    monkeypatch.setattr(C, "RAW_CSV", path)
    monkeypatch.setattr(C, "ZENODO_BYTES", 3)
    path.write_text("abc")
    assert data.download_csv() == path
    path.write_text("too long")
    with pytest.raises(OSError):
        data.download_csv()


def test_splits_do_not_overlap_and_2010_is_never_trained_on():
    df = pd.concat([table(s, f"{y}-06-01", 5) for y in (2009, 2010, 2012, 2013, 2014) for s in (16, 17)], ignore_index=True)
    parts = data.split(df)
    used = np.concatenate([p.index for p in parts.values()])
    assert len(used) == len(set(used))
    assert 2010 not in set(parts["train"]["Datetimes"].dt.year)
    assert set(parts["test_f16_2010"]["ID_SC"]) == {16}


def test_windows_never_mix_satellites_and_keep_gaps_as_nan():
    a, b = table(16, "2012-01-01", 200, 10.0), table(17, "2012-01-01", 200, 5.0)
    a = a.drop(index=range(20, 30))
    X, times, sats = windows.make_windows(pd.concat([a, b]), FEATURES, seq_len=96)
    assert X.shape == (4, 96, 2)
    assert np.isnan(X[0, 20:30, 0]).all() and np.isfinite(X[0, 30:, 0]).all()
    assert np.nanmin(X[sats == 16, :, 0]) >= 10 and np.nanmax(X[sats == 17, :, 0]) < 6


def test_windows_do_not_bridge_long_gaps():
    df = pd.concat([table(16, "2011-01-01", 100), table(16, "2012-01-01", 100)])
    X, times, _ = windows.make_windows(df, FEATURES, seq_len=96)
    assert sorted(pd.DatetimeIndex(times).year) == [2011, 2012]


def test_short_stretches_are_padded_and_sparse_ones_skipped():
    df = pd.concat([table(16, "2012-01-01", 40), table(16, "2012-02-01", 5), table(16, "2012-03-01", 130)])
    X, times, sats = windows.make_windows(df, FEATURES, seq_len=96)
    assert np.isfinite(X[..., 0]).sum(axis=1).tolist() == [40, 96, 34]
    assert np.isnan(X[0, 40:]).all()
    assert windows.coverage(df, times, sats) == pytest.approx(170 / 175)


def test_hiding_never_removes_every_target_value():
    X = np.full((1, 96, 2), np.nan, "float32")
    X[0, 86:, 0] = 1
    hidden, mask = windows.hide_tail(X, 15)
    assert not mask.any() and np.isfinite(hidden[..., 0]).sum() == 10


@pytest.mark.parametrize("hide", [windows.hide_block, windows.hide_tail])
def test_hiding_removes_only_the_target(hide):
    X = np.random.default_rng(0).normal(size=(50, 96, 3)).astype("float32")
    X[:, :5, 0] = np.nan
    hidden, mask = hide(X, 10)
    assert np.isnan(hidden[..., 0][mask]).all() and np.isfinite(X[..., 0][mask]).all()
    np.testing.assert_array_equal(hidden[..., 1:], X[..., 1:])
    visible = ~mask & np.isfinite(X[..., 0])
    np.testing.assert_array_equal(hidden[..., 0][visible], X[..., 0][visible])
    assert np.isfinite(X[..., 0]).sum() - np.isfinite(hidden[..., 0]).sum() == mask.sum()


def test_scaler_round_trip():
    X = np.random.default_rng(0).normal(10, 2, (20, 96, 3))
    X[0, 0, 0] = np.nan
    scaler = windows.Scaler().fit(X)
    np.testing.assert_allclose(scaler.inverse_target(scaler.transform(X)[..., 0]), X[..., 0], atol=1e-5)


def test_metrics_climatology_and_interpolation():
    y = np.array([1.0, 2.0, 3.0])
    assert evaluate.metrics(y, y)["R2"] == 1 and evaluate.metrics(y, y + 1)["bias"] == 1
    with pytest.raises(ValueError):
        evaluate.metrics(y, y[:2])
    lat, mlt = np.array([65.2, 65.7, 80.0]), np.array([1.1, 1.9, 12.0])
    np.testing.assert_allclose(evaluate.Climatology().fit(lat, mlt, y).predict(lat, mlt), [1.5, 1.5, 3])
    X = np.array([1, np.nan, 3, np.nan]).reshape(1, 4, 1)
    np.testing.assert_allclose(evaluate.interpolate(X), [[1, 2, 3, 3]])


def test_mlt_round_trip():
    mlt = np.array([0.0, 5.5, 12.0, 23.5])
    angle = mlt * 2 * np.pi / 24
    np.testing.assert_allclose(evaluate.mlt_from_cyclic(np.sin(angle), np.cos(angle)), mlt, atol=1e-9)
