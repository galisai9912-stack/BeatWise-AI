"""WFDB record loading and DS1/DS2 annotated-beat dataset construction."""

from collections import Counter

import numpy as np
import pandas as pd
import wfdb

from config import CLASSES, DS1_RECORDS, DS2_RECORDS, MITDB_DIR
from src.beat_extraction import map_annotation, segment_beats
from src.feature_extraction import extract_features
from src.preprocessing import filter_ecg, select_channel


def load_record(record_path: str):
    """Read a WFDB record and annotation, selecting a single consistent ECG lead."""
    record = wfdb.rdrecord(record_path)
    signal, channel_index, channel_name = select_channel(
        record.p_signal, record.sig_name or []
    )
    annotation = wfdb.rdann(record_path, "atr")
    return signal, float(record.fs), annotation.sample, annotation.symbol, {
        "channel_index": channel_index, "channel_name": channel_name,
    }


def build_dataset(records: tuple[str, ...], data_dir=MITDB_DIR):
    """Build features from annotated beats and collect class counts before/after edges."""
    feature_rows, labels, groups = [], [], []
    before_counts, after_counts = Counter(), Counter()
    channel_choices = {}
    for record_id in records:
        record_path = str(data_dir / record_id)
        signal, fs, peaks, symbols, channel = load_record(record_path)
        channel_choices[record_id] = channel
        filtered = filter_ecg(signal, fs)
        supported = [(int(peak), map_annotation(symbol))
                     for peak, symbol in zip(peaks, symbols)
                     if map_annotation(symbol) is not None]
        before_counts.update(label for _, label in supported)
        usable = [(peak, label) for peak, label in supported
                  if peak >= round(0.25 * fs) and peak + round(0.45 * fs) <= len(filtered)]
        after_counts.update(label for _, label in usable)
        if not usable:
            continue
        beat_windows, kept_peaks = segment_beats(
            filtered, np.array([peak for peak, _ in usable]), fs
        )
        usable_labels = [label for _, label in usable]
        if len(kept_peaks) != len(usable_labels):
            raise RuntimeError(f"Segmentation count mismatch for record {record_id}.")
        for index, window in enumerate(beat_windows):
            previous_rr = ((kept_peaks[index] - kept_peaks[index - 1]) / fs
                           if index > 0 else np.nan)
            next_rr = ((kept_peaks[index + 1] - kept_peaks[index]) / fs
                       if index + 1 < len(kept_peaks) else np.nan)
            feature_rows.append(extract_features(window, previous_rr, next_rr))
        labels.extend(usable_labels)
        groups.extend([record_id] * len(usable_labels))
    if not feature_rows:
        raise RuntimeError("No supported annotated beats were extracted.")
    return (np.vstack(feature_rows), np.asarray(labels), np.asarray(groups),
            {"before_edge_exclusion": {c: int(before_counts[c]) for c in CLASSES},
             "after_edge_exclusion": {c: int(after_counts[c]) for c in CLASSES},
             "channel_choices": channel_choices})


def get_record_ids(data_dir=MITDB_DIR) -> list[str]:
    """Return configured records present as local WFDB headers."""
    return [record for record in (*DS1_RECORDS, *DS2_RECORDS)
            if (data_dir / f"{record}.hea").exists()]


def records_frame(data_dir=MITDB_DIR) -> pd.DataFrame:
    """Describe locally available dataset records for the dashboard."""
    return pd.DataFrame({
        "record": get_record_ids(data_dir),
    })
