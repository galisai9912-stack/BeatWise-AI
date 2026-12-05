"""Beat-candidate detection and model inference for the research dashboard."""

import numpy as np
from wfdb import processing

from config import MODEL_DIR
from src.beat_extraction import segment_beats
from src.feature_extraction import extract_features
from src.preprocessing import filter_ecg


MIN_INFERENCE_SECONDS = 10


def assess_signal_quality(signal: np.ndarray, sampling_rate: float) -> dict:
    """Run basic integrity checks and return user-facing warnings, not a clinical score."""
    values = np.asarray(signal, dtype=float)
    warnings = []
    if values.ndim != 1:
        return {"acceptable": False, "warnings": ["Expected a single ECG channel."]}
    if not np.all(np.isfinite(values)):
        return {"acceptable": False, "warnings": ["Signal contains missing or non-finite samples."]}
    if sampling_rate < 50 or sampling_rate > 2000:
        warnings.append("Sampling rate is outside the supported 50–2000 Hz range.")
    if values.size < sampling_rate * MIN_INFERENCE_SECONDS:
        warnings.append(
            f"At least {MIN_INFERENCE_SECONDS} seconds are recommended for WFDB XQRS detection."
        )
    if values.size and (np.std(values) < 1e-8 or np.ptp(values) < 1e-8):
        warnings.append("Signal is flat or has negligible amplitude.")
    return {"acceptable": not any(
        warning.startswith(("Sampling rate", "Signal is flat", "Signal contains"))
        for warning in warnings
    ), "warnings": warnings}


def detect_candidate_peaks(filtered_signal: np.ndarray, sampling_rate: float) -> np.ndarray:
    """Detect approximate R-peak candidates with WFDB's XQRS implementation."""
    signal = np.asarray(filtered_signal, dtype=float)
    if signal.ndim != 1 or sampling_rate < 50 or sampling_rate > 2000:
        raise ValueError("Expected a 1D ECG and a sampling rate between 50 and 2000 Hz.")
    if signal.size < sampling_rate * MIN_INFERENCE_SECONDS:
        raise ValueError(
            f"WFDB XQRS candidate detection requires at least {MIN_INFERENCE_SECONDS} seconds."
        )
    try:
        return np.asarray(
            processing.xqrs_detect(sig=signal, fs=sampling_rate, verbose=False),
            dtype=int,
        )
    except Exception as exc:
        raise RuntimeError(f"WFDB XQRS candidate detection failed: {exc}") from exc


def predict_beats(signal: np.ndarray, sampling_rate: float, model_path=None,
                  peak_samples=None):
    """Filter an ECG, segment supplied or detected peaks, and return model outputs."""
    import joblib

    model_path = model_path or (MODEL_DIR / "beatwise_rf.joblib")
    if not model_path.exists():
        raise FileNotFoundError("Trained model is unavailable. Run: python -m src.train")
    quality = assess_signal_quality(signal, sampling_rate)
    if not quality["acceptable"]:
        raise ValueError("; ".join(quality["warnings"]))
    filtered = filter_ecg(signal, sampling_rate)
    peaks = (detect_candidate_peaks(filtered, sampling_rate) if peak_samples is None
             else np.asarray(peak_samples, dtype=int))
    windows, kept_peaks = segment_beats(filtered, peaks, sampling_rate)
    if not len(windows):
        return filtered, kept_peaks, np.array([]), np.empty((0, 0))
    features = []
    for index, (window, peak) in enumerate(zip(windows, kept_peaks)):
        previous_rr = ((peak - kept_peaks[index - 1]) / sampling_rate
                       if index else np.nan)
        next_rr = ((kept_peaks[index + 1] - peak) / sampling_rate
                   if index + 1 < len(kept_peaks) else np.nan)
        features.append(extract_features(window, previous_rr, next_rr))
    estimator = joblib.load(model_path)
    predicted = estimator.predict(np.vstack(features))
    confidence = (estimator.predict_proba(np.vstack(features))
                  if hasattr(estimator, "predict_proba") else np.empty((len(features), 0)))
    return filtered, kept_peaks, predicted, confidence
