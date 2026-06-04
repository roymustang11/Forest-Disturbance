"""
Baseline radar change-detection algorithms for forest disturbance.

Implemented detectors (per-pixel time series, dB scale):

1. ``median_drop`` - simplest baseline. Compares the post-window median to
   a stable pre-window median; flags drops larger than ``threshold_db``.

2. ``zscore`` - standardises each observation against the pre-disturbance
   reference distribution (mean, std). Flags |z| above ``z_threshold`` for
   ``min_consecutive`` consecutive observations to suppress speckle.

3. ``cusum`` - cumulative sum control chart. Tracks the running sum of
   negative deviations from the reference mean; alerts when the negative
   CUSUM exceeds a decision threshold ``h``. Sensitive to small persistent
   drops -- the regime that bark beetle, drought stress, and selective
   logging produce.

4. ``probabilistic_alert`` - lightweight near-real-time-style probabilistic
   detector. Computes
   the probability that an observation is drawn from a "disturbed" Gaussian
   vs. the stable forest reference Gaussian, then accumulates evidence
   across consecutive observations (Bayesian-style). Alerts when posterior
   probability of disturbance crosses ``p_threshold``. Gives a *date* and a
   *confidence*, matching the kind of output expected from alerting systems.

All functions take a 1D numpy array (time series for one pixel) and return
either a boolean alert array, an alert index, or an (index, confidence)
tuple. Higher-level helpers map them across an array of pixels.

Note: this is a small research prototype. It implements simple, transparent
baselines that are useful for learning and comparison, not an operational
forest-alert product.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _split_reference(ts: np.ndarray, ref_end: int) -> tuple[np.ndarray, np.ndarray]:
    return ts[:ref_end], ts[ref_end:]


def _safe_std(x: np.ndarray, floor: float = 0.5) -> float:
    """Std with a floor to avoid divide-by-zero on quiet pixels (dB)."""
    s = float(np.nanstd(x, ddof=1)) if len(x) > 1 else floor
    return max(s, floor)


# ---------------------------------------------------------------------------
# 1. Median-drop baseline
# ---------------------------------------------------------------------------

def median_drop(
    ts: np.ndarray,
    ref_end: int,
    threshold_db: float = 2.0,
    monitor_window: int = 5,
) -> int | None:
    """Return the first index after ``ref_end`` where a rolling-median drop
    larger than ``threshold_db`` is observed, otherwise ``None``.
    """
    ref, monitor = _split_reference(ts, ref_end)
    if len(ref) == 0 or len(monitor) < monitor_window:
        return None
    ref_med = np.nanmedian(ref)
    for i in range(monitor_window, len(monitor) + 1):
        win = monitor[i - monitor_window : i]
        if (ref_med - np.nanmedian(win)) >= threshold_db:
            return ref_end + i - 1
    return None


# ---------------------------------------------------------------------------
# 2. Z-score detector
# ---------------------------------------------------------------------------

def zscore_detector(
    ts: np.ndarray,
    ref_end: int,
    z_threshold: float = 2.5,
    min_consecutive: int = 3,
) -> int | None:
    """First index where ``min_consecutive`` consecutive observations have
    z < -``z_threshold`` (a sustained drop). dB inputs.
    """
    ref, monitor = _split_reference(ts, ref_end)
    if len(ref) < 5 or len(monitor) < min_consecutive:
        return None
    mu, sigma = float(np.nanmean(ref)), _safe_std(ref)
    z = (monitor - mu) / sigma
    streak = 0
    for i, zi in enumerate(z):
        if zi <= -z_threshold:
            streak += 1
            if streak >= min_consecutive:
                return ref_end + i
        else:
            streak = 0
    return None


# ---------------------------------------------------------------------------
# 3. CUSUM detector
# ---------------------------------------------------------------------------

def cusum_detector(
    ts: np.ndarray,
    ref_end: int,
    k: float = 0.5,
    h: float = 5.0,
) -> int | None:
    """Negative CUSUM control chart on standardised residuals.

    ``k`` is the allowance / reference value (in std units) and ``h`` is the
    decision threshold. Standard SPC choices.
    """
    ref, monitor = _split_reference(ts, ref_end)
    if len(ref) < 5 or len(monitor) == 0:
        return None
    mu, sigma = float(np.nanmean(ref)), _safe_std(ref)
    s_neg = 0.0
    for i, x in enumerate(monitor):
        z = (x - mu) / sigma
        s_neg = min(0.0, s_neg + z + k)
        if -s_neg >= h:
            return ref_end + i
    return None


# ---------------------------------------------------------------------------
# 4. Probabilistic near-real-time-style detector
# ---------------------------------------------------------------------------

@dataclass
class ProbAlert:
    index: int | None
    confidence: float
    posterior_series: np.ndarray


def probabilistic_alert(
    ts: np.ndarray,
    ref_end: int,
    disturbed_offset_db: float = 3.0,
    prior: float = 0.05,
    p_threshold: float = 0.85,
    sigma_floor: float = 0.7,
) -> ProbAlert:
    """Bayesian-style sequential disturbance detector.

    Reference: "stable forest" likelihood is N(mu_F, sigma_F) estimated from
    the pre-disturbance window. "Disturbed forest" likelihood is N(mu_F -
    disturbed_offset_db, sigma_F). For each new observation we update the
    posterior probability that the pixel is disturbed using a simple
    sequential Bayes update; consecutive low-backscatter observations make
    the posterior climb. An alert is raised the first time the posterior
    crosses ``p_threshold``.

    This is a deliberately simple conditional-probability alerting baseline,
    not an operational disturbance-monitoring algorithm.
    """
    ref, monitor = _split_reference(ts, ref_end)
    if len(ref) < 5 or len(monitor) == 0:
        return ProbAlert(index=None, confidence=0.0, posterior_series=np.array([]))

    mu_f = float(np.nanmean(ref))
    sigma_f = max(_safe_std(ref), sigma_floor)
    mu_d = mu_f - disturbed_offset_db

    p = prior
    posteriors = np.zeros(len(monitor))
    alert_idx: int | None = None
    alert_conf = 0.0

    for i, x in enumerate(monitor):
        if not np.isfinite(x):
            posteriors[i] = p
            continue
        like_f = stats.norm.pdf(x, mu_f, sigma_f)
        like_d = stats.norm.pdf(x, mu_d, sigma_f)
        num = like_d * p
        den = num + like_f * (1.0 - p)
        p = float(num / den) if den > 0 else p
        posteriors[i] = p
        if alert_idx is None and p >= p_threshold:
            alert_idx = ref_end + i
            alert_conf = p

    return ProbAlert(index=alert_idx, confidence=alert_conf, posterior_series=posteriors)


# ---------------------------------------------------------------------------
# Mapping helpers
# ---------------------------------------------------------------------------

DETECTORS: dict[str, Callable] = {
    "median_drop": median_drop,
    "zscore": zscore_detector,
    "cusum": cusum_detector,
    "probabilistic": probabilistic_alert,
}


def detect_pixels(
    stack: np.ndarray,
    dates: pd.DatetimeIndex,
    ref_end_date: str,
    detector: str = "probabilistic",
    **kwargs,
) -> pd.DataFrame:
    """Apply a detector to every pixel column of ``stack`` (T x N).

    Returns a DataFrame with columns: ``pixel``, ``alert_date``,
    ``confidence``, ``alert_idx``. Pixels with no alert have ``NaT`` in
    ``alert_date``.
    """
    if detector not in DETECTORS:
        raise ValueError(f"Unknown detector {detector!r}. Choose from {list(DETECTORS)}.")
    fn = DETECTORS[detector]
    ref_end = int(np.searchsorted(dates, pd.Timestamp(ref_end_date)))

    rows = []
    for j in range(stack.shape[1]):
        ts = stack[:, j]
        if detector == "probabilistic":
            res = fn(ts, ref_end, **kwargs)
            idx = res.index
            conf = res.confidence
        else:
            idx = fn(ts, ref_end, **kwargs)
            conf = 1.0 if idx is not None else 0.0
        rows.append(
            {
                "pixel": j,
                "alert_idx": idx,
                "alert_date": dates[idx] if idx is not None else pd.NaT,
                "confidence": conf,
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "median_drop",
    "zscore_detector",
    "cusum_detector",
    "probabilistic_alert",
    "ProbAlert",
    "detect_pixels",
    "DETECTORS",
]
