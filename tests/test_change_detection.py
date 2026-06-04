"""Smoke tests for change_detection.py - run with ``python -m pytest`` or
just ``python tests/test_change_detection.py``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.change_detection import (
    cusum_detector,
    median_drop,
    probabilistic_alert,
    zscore_detector,
    detect_pixels,
)


def _make_ts(n_pre: int = 30, n_post: int = 30, drop_db: float = 4.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    pre = rng.normal(-10.0, 1.0, n_pre)
    post = rng.normal(-10.0 - drop_db, 1.0, n_post)
    return np.concatenate([pre, post]), n_pre


def test_median_drop_detects_clear_drop():
    ts, ref = _make_ts(drop_db=5.0)
    idx = median_drop(ts, ref, threshold_db=2.0, monitor_window=5)
    assert idx is not None and idx >= ref


def test_zscore_detects_clear_drop():
    ts, ref = _make_ts(drop_db=5.0)
    idx = zscore_detector(ts, ref, z_threshold=2.0, min_consecutive=3)
    assert idx is not None and idx >= ref


def test_cusum_detects_persistent_small_drop():
    ts, ref = _make_ts(drop_db=1.5)
    idx = cusum_detector(ts, ref, k=0.5, h=4.0)
    assert idx is not None


def test_probabilistic_returns_high_confidence():
    ts, ref = _make_ts(drop_db=4.0)
    res = probabilistic_alert(ts, ref, disturbed_offset_db=3.0, p_threshold=0.85)
    assert res.index is not None
    assert res.confidence >= 0.85


def test_no_false_alarm_on_stable_series():
    rng = np.random.default_rng(42)
    ts = rng.normal(-10.0, 1.0, 60)
    assert median_drop(ts, 30, threshold_db=2.0, monitor_window=5) is None
    assert zscore_detector(ts, 30, z_threshold=2.5, min_consecutive=3) is None
    assert cusum_detector(ts, 30, k=0.5, h=5.0) is None
    res = probabilistic_alert(ts, 30, p_threshold=0.85)
    assert res.index is None


def test_detect_pixels_dataframe_shape():
    rng = np.random.default_rng(1)
    n_t, n_pix = 60, 8
    stack = rng.normal(-10.0, 1.0, (n_t, n_pix))
    stack[30:, :4] -= 5.0
    dates = pd.date_range("2019-01-01", periods=n_t, freq="12D")
    out = detect_pixels(stack, dates, ref_end_date=dates[30].strftime("%Y-%m-%d"))
    assert len(out) == n_pix
    assert {"pixel", "alert_date", "confidence"}.issubset(out.columns)
    assert out.loc[out.pixel < 4, "alert_date"].notna().all()


if __name__ == "__main__":
    test_median_drop_detects_clear_drop()
    test_zscore_detects_clear_drop()
    test_cusum_detects_persistent_small_drop()
    test_probabilistic_returns_high_confidence()
    test_no_false_alarm_on_stable_series()
    test_detect_pixels_dataframe_shape()
    print("All change_detection smoke tests passed.")
