"""Heartbeat morphology and local RR-interval feature extraction."""

import numpy as np
from scipy.signal import resample

from config import MORPHOLOGY_POINTS


def feature_names() -> list[str]:
    """Return names in the exact order produced by ``extract_features``."""
    morphology = [f"morphology_{index:03d}" for index in range(MORPHOLOGY_POINTS)]
    return morphology + [
        "mean", "standard_deviation", "minimum", "maximum", "peak_to_peak",
        "derivative_rms", "previous_rr_seconds", "following_rr_seconds",
        "following_to_previous_rr_ratio",
    ]


def extract_features(window: np.ndarray, previous_rr: float = np.nan,
                     next_rr: float = np.nan) -> np.ndarray:
    """Return morphology samples and interpretable amplitude/RR summary features."""
    beat = np.asarray(window, dtype=float)
    if beat.ndim != 1 or beat.size < 8 or not np.all(np.isfinite(beat)):
        raise ValueError("Beat window must be a finite 1D array with at least 8 samples.")
    centered = beat - np.median(beat)
    scale = np.percentile(np.abs(centered), 95)
    normalized = centered / scale if scale > 1e-8 else centered
    morphology = resample(normalized, MORPHOLOGY_POINTS)
    derivative = np.diff(normalized)
    summary = np.array([
        np.mean(beat), np.std(beat), np.min(beat), np.max(beat),
        np.percentile(beat, 95) - np.percentile(beat, 5),
        np.sqrt(np.mean(np.square(derivative))),
        previous_rr, next_rr,
        (next_rr / previous_rr if np.isfinite(previous_rr) and previous_rr > 0
         and np.isfinite(next_rr) else np.nan),
    ], dtype=float)
    return np.concatenate((morphology, summary))
