"""ECG channel selection and noise-reduction filters."""

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt

from config import HIGH_CUT_HZ, LOW_CUT_HZ, POWERLINE_HZ, PREFERRED_CHANNEL


def select_channel(signal: np.ndarray, signal_names: list[str] | tuple[str, ...],
                   preferred: str = PREFERRED_CHANNEL) -> tuple[np.ndarray, int, str]:
    """Return one ECG channel, preferring the named lead and documenting fallback."""
    data = np.asarray(signal)
    if data.ndim == 1:
        return data.astype(float, copy=False), 0, (signal_names[0] if signal_names else "channel 0")
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError("ECG signal must be a non-empty 1D or 2D array.")
    names = [str(name).strip() for name in signal_names]
    for index, name in enumerate(names):
        if preferred.lower() in name.lower():
            return data[:, index].astype(float, copy=False), index, name
    label = names[0] if names else "channel 0"
    return data[:, 0].astype(float, copy=False), 0, label


def filter_ecg(signal: np.ndarray, sampling_rate: float) -> np.ndarray:
    """Remove baseline wander and high-frequency noise; reject invalid inputs."""
    values = np.asarray(signal, dtype=float)
    if values.ndim != 1 or values.size < 16:
        raise ValueError("ECG signal must be a 1D array with at least 16 samples.")
    if not np.all(np.isfinite(values)):
        raise ValueError("ECG signal contains non-finite samples.")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Sampling rate must be a positive finite number.")
    nyquist = sampling_rate / 2.0
    high_cut = min(HIGH_CUT_HZ, nyquist * 0.95)
    if LOW_CUT_HZ >= high_cut:
        raise ValueError("Sampling rate is too low for the configured ECG bandpass.")

    filtered = values
    if POWERLINE_HZ < nyquist:
        b, a = iirnotch(POWERLINE_HZ, Q=30, fs=sampling_rate)
        filtered = filtfilt(b, a, filtered)
    sos = butter(4, (LOW_CUT_HZ, high_cut), btype="bandpass",
                 fs=sampling_rate, output="sos")
    return sosfiltfilt(sos, filtered)
