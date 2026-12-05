"""AAMI-inspired annotation mapping and fixed-window beat segmentation."""

import numpy as np

from config import WINDOW_AFTER_SEC, WINDOW_BEFORE_SEC

ANNOTATION_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
}


def map_annotation(symbol: str) -> str | None:
    """Map supported MIT-BIH beat symbols; return None for unsupported symbols."""
    return ANNOTATION_MAP.get(str(symbol))


def segment_beats(signal: np.ndarray, peak_samples: np.ndarray,
                  sampling_rate: float, before_sec: float = WINDOW_BEFORE_SEC,
                  after_sec: float = WINDOW_AFTER_SEC) -> tuple[np.ndarray, np.ndarray]:
    """Extract edge-safe fixed-duration windows; return windows and kept peaks."""
    values = np.asarray(signal, dtype=float)
    peaks = np.asarray(peak_samples, dtype=int).reshape(-1)
    if values.ndim != 1 or sampling_rate <= 0 or before_sec < 0 or after_sec <= 0:
        raise ValueError("Signal, sampling rate, or beat-window settings are invalid.")
    before = int(round(before_sec * sampling_rate))
    after = int(round(after_sec * sampling_rate))
    valid = peaks[(peaks >= before) & (peaks + after <= values.size)]
    if valid.size == 0:
        return np.empty((0, before + after), dtype=float), valid
    windows = np.stack([values[p - before:p + after] for p in valid])
    return windows, valid
