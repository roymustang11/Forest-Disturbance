"""Tests for the chunk-assembly logic in data_utils.

These tests do **not** require Earth Engine. They simulate the JSON shape
that ``ee.FeatureCollection.getInfo()`` produces after a sampleRegions call
on a stacked S1 image, including realistic band names like
``S1B_IW_GRDH_1SDV_20180103T165102_20180103T165127_009156_010777_B6E2_VV``.
"""

from __future__ import annotations

import math
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.data_utils import (
    HANSEN_GFC_VERSION,
    _assemble_chunk_matrix,
    extract_s1_pixel_stack,
    get_hansen_loss,
)


REAL_LIKE_BAND_NAMES = [
    "S1A_IW_GRDH_1SDV_20180103T165102_20180103T165127_020027_022270_3F2D_VV",
    "S1B_IW_GRDH_1SDV_20180109T165020_20180109T165045_009156_010777_B6E2_VV",
    "S1A_IW_GRDH_1SDV_20180115T165102_20180115T165127_020202_022801_45F1_VV",
]


def _fake_features(band_names, values_by_pid):
    feats = []
    for pid, vals in values_by_pid.items():
        props = {"pid": pid}
        for name, v in zip(band_names, vals):
            if v is not None:
                props[name] = v
        feats.append({"properties": props})
    return feats


def test_assemble_simple():
    feats = _fake_features(
        REAL_LIKE_BAND_NAMES,
        {0: [-10.5, -11.0, -10.7], 1: [-9.2, -9.5, -9.8]},
    )
    mat = _assemble_chunk_matrix(REAL_LIKE_BAND_NAMES, feats, n_pts=2)
    assert mat.shape == (3, 2)
    np.testing.assert_allclose(mat[:, 0], [-10.5, -11.0, -10.7])
    np.testing.assert_allclose(mat[:, 1], [-9.2, -9.5, -9.8])


def test_assemble_with_missing_values():
    feats = _fake_features(
        REAL_LIKE_BAND_NAMES,
        {0: [-10.5, None, -10.7], 1: [None, -9.5, None]},
    )
    mat = _assemble_chunk_matrix(REAL_LIKE_BAND_NAMES, feats, n_pts=2)
    assert mat.shape == (3, 2)
    assert math.isnan(mat[1, 0])
    assert math.isnan(mat[0, 1])
    assert math.isnan(mat[2, 1])
    assert mat[0, 0] == -10.5
    assert mat[2, 0] == -10.7
    assert mat[1, 1] == -9.5


def test_assemble_handles_reordered_features():
    feats = _fake_features(
        REAL_LIKE_BAND_NAMES,
        {2: [-12.0, -12.5, -12.1], 0: [-10.5, -11.0, -10.7], 1: [-9.2, -9.5, -9.8]},
    )
    feats = list(reversed(feats))
    mat = _assemble_chunk_matrix(REAL_LIKE_BAND_NAMES, feats, n_pts=3)
    assert mat.shape == (3, 3)
    np.testing.assert_allclose(mat[:, 0], [-10.5, -11.0, -10.7])
    np.testing.assert_allclose(mat[:, 1], [-9.2, -9.5, -9.8])
    np.testing.assert_allclose(mat[:, 2], [-12.0, -12.5, -12.1])


def test_assemble_empty_pixels_are_nan():
    feats = []
    mat = _assemble_chunk_matrix(REAL_LIKE_BAND_NAMES, feats, n_pts=4)
    assert mat.shape == (3, 4)
    assert np.isnan(mat).all()


def test_hansen_version_is_current_and_shared_by_helpers():
    assert HANSEN_GFC_VERSION == "UMD/hansen/global_forest_change_2025_v1_13"

    get_hansen_sig = inspect.signature(get_hansen_loss)
    assert get_hansen_sig.parameters["version"].default == HANSEN_GFC_VERSION

    stack_sig = inspect.signature(extract_s1_pixel_stack)
    assert stack_sig.parameters["hansen_version"].default == HANSEN_GFC_VERSION


if __name__ == "__main__":
    test_assemble_simple()
    test_assemble_with_missing_values()
    test_assemble_handles_reordered_features()
    test_assemble_empty_pixels_are_nan()
    test_hansen_version_is_current_and_shared_by_helpers()
    print("All data_utils chunk-assembly tests passed.")
