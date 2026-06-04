"""
Validation utilities: compare radar-derived disturbance alerts against the
Hansen Global Forest Change loss-year reference.

Two angles of comparison:

1. *Spatial agreement* (per pixel): does the detector flag pixels that
   Hansen also flagged as forest loss within a tolerance window?
   -> confusion matrix, precision, recall, F1, IoU.

2. *Temporal agreement* (per detected pixel): how close is the radar alert
   date to the Hansen loss year?
   -> distribution of date differences, fraction within +-1 year.

Hansen labels are annual (loss year only) so temporal validation is
necessarily coarse. For Šumava specifically there are also published
bark-beetle disturbance maps (Senf, Seidl) that could be plugged in later
via the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)


# ---------------------------------------------------------------------------
# Spatial agreement
# ---------------------------------------------------------------------------

@dataclass
class SpatialMetrics:
    confusion: np.ndarray
    precision: float
    recall: float
    f1: float
    iou: float
    n_predicted: int
    n_reference: int

    def as_dict(self) -> dict:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "iou": self.iou,
            "n_predicted_disturbed": self.n_predicted,
            "n_reference_disturbed": self.n_reference,
            "tn": int(self.confusion[0, 0]),
            "fp": int(self.confusion[0, 1]),
            "fn": int(self.confusion[1, 0]),
            "tp": int(self.confusion[1, 1]),
        }


def spatial_agreement(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> SpatialMetrics:
    """Compare two binary masks (1=disturbed, 0=stable). Optional
    ``valid_mask`` restricts evaluation to forested pixels.
    """
    pred = pred_mask.astype(bool).ravel()
    ref = ref_mask.astype(bool).ravel()
    if valid_mask is not None:
        v = valid_mask.astype(bool).ravel()
        pred = pred[v]
        ref = ref[v]

    cm = confusion_matrix(ref, pred, labels=[0, 1])
    p = precision_score(ref, pred, zero_division=0)
    r = recall_score(ref, pred, zero_division=0)
    f = f1_score(ref, pred, zero_division=0)
    inter = np.logical_and(pred, ref).sum()
    union = np.logical_or(pred, ref).sum()
    iou = float(inter / union) if union > 0 else 0.0

    return SpatialMetrics(
        confusion=cm,
        precision=float(p),
        recall=float(r),
        f1=float(f),
        iou=iou,
        n_predicted=int(pred.sum()),
        n_reference=int(ref.sum()),
    )


def precision_recall_curve_from_scores(
    scores: np.ndarray,
    ref_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
):
    """PR curve from continuous detector scores (e.g. posterior probability)
    versus a binary reference. Returns (precisions, recalls, thresholds, AP).
    """
    s = scores.ravel()
    r = ref_mask.astype(bool).ravel()
    if valid_mask is not None:
        v = valid_mask.astype(bool).ravel()
        s = s[v]
        r = r[v]
    finite = np.isfinite(s)
    s = s[finite]
    r = r[finite]
    p, rec, thr = precision_recall_curve(r, s)
    ap = average_precision_score(r, s) if r.any() else float("nan")
    return p, rec, thr, ap


# ---------------------------------------------------------------------------
# Temporal agreement
# ---------------------------------------------------------------------------

def temporal_agreement(
    alerts: pd.DataFrame,
    hansen_years: Iterable[int],
    tolerance_years: int = 1,
) -> pd.DataFrame:
    """For each alerted pixel, compute the year diff vs. Hansen loss year.

    ``alerts`` must have columns ``pixel``, ``alert_date``, ``hansen_year``
    (NaN where Hansen says no loss).
    """
    df = alerts.dropna(subset=["alert_date", "hansen_year"]).copy()
    df["alert_year"] = pd.to_datetime(df["alert_date"]).dt.year
    df["year_diff"] = df["alert_year"] - df["hansen_year"].astype(int)
    df["within_tolerance"] = df["year_diff"].abs() <= tolerance_years
    return df


def summarise_temporal(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n": 0}
    return {
        "n": len(df),
        "median_year_diff": float(df["year_diff"].median()),
        "mean_year_diff": float(df["year_diff"].mean()),
        "frac_within_1y": float(df["within_tolerance"].mean()),
    }


__all__ = [
    "SpatialMetrics",
    "spatial_agreement",
    "precision_recall_curve_from_scores",
    "temporal_agreement",
    "summarise_temporal",
]
