import numpy as np
import pytest
from types import SimpleNamespace
from sklearn.dummy import DummyClassifier

from config import DS1_RECORDS, DS2_RECORDS, validate_patient_split
from src.beat_extraction import map_annotation, segment_beats
from src.data_loader import load_record
from src.evaluate import calculate_metrics, patient_bootstrap_confidence_intervals
from src.feature_extraction import extract_features
from src.leakage_demo import create_split_indices
from src.predict import assess_signal_quality, detect_candidate_peaks, predict_beats
from src.preprocessing import filter_ecg, select_channel


@pytest.mark.parametrize("symbol,expected", [
    ("N", "N"), ("L", "N"), ("R", "N"), ("e", "N"), ("j", "N"),
    ("A", "S"), ("a", "S"), ("J", "S"), ("S", "S"),
    ("V", "V"), ("E", "V"), ("F", "F"),
])
def test_annotation_mapping(symbol, expected):
    assert map_annotation(symbol) == expected


def test_unsupported_annotations_are_excluded():
    assert map_annotation("/") is None
    assert map_annotation("?") is None


def test_filter_reduces_baseline_drift_and_preserves_signal():
    fs = 360
    time = np.arange(fs * 4) / fs
    signal = np.sin(2 * np.pi * 1.2 * time) + 0.8 * np.sin(2 * np.pi * 0.15 * time)
    filtered = filter_ecg(signal, fs)
    assert filtered.shape == signal.shape
    assert np.std(filtered) < np.std(signal)
    assert np.all(np.isfinite(filtered))


def test_filter_rejects_non_finite_samples():
    with pytest.raises(ValueError, match="non-finite"):
        filter_ecg(np.array([0.0, 1.0, np.nan] + [0.0] * 20), 360)


def test_channel_prefers_mlii_and_documents_fallback():
    data = np.arange(12).reshape(6, 2)
    selected, index, name = select_channel(data, ["V1", "MLII"])
    assert index == 1 and name == "MLII"
    np.testing.assert_array_equal(selected, data[:, 1])
    _, index, _ = select_channel(data, ["V1", "V2"])
    assert index == 0


def test_wfdb_record_loading_selects_preferred_signal(monkeypatch, tmp_path):
    from src import data_loader

    record = SimpleNamespace(
        p_signal=np.arange(20, dtype=float).reshape(10, 2),
        fs=360, sig_name=["V1", "MLII"],
    )
    annotation = SimpleNamespace(sample=np.array([3, 7]), symbol=["N", "V"])
    monkeypatch.setattr(data_loader.wfdb, "rdrecord", lambda _: record)
    monkeypatch.setattr(data_loader.wfdb, "rdann", lambda *_: annotation)
    signal, fs, peaks, symbols, channel = load_record(str(tmp_path / "100"))
    assert fs == 360
    assert channel["channel_name"] == "MLII"
    np.testing.assert_array_equal(signal, record.p_signal[:, 1])
    assert peaks.tolist() == [3, 7]
    assert symbols == ["N", "V"]


def test_downloader_skips_complete_local_records_and_logs(tmp_path, monkeypatch):
    from src import download_data

    record_dir = tmp_path / "wfdb"
    record_dir.mkdir()
    for suffix in (".hea", ".dat", ".atr"):
        (record_dir / f"100{suffix}").write_text("local", encoding="utf-8")
    monkeypatch.setattr(download_data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(
        download_data.wfdb, "dl_database",
        lambda *_args, **_kwargs: pytest.fail("Complete local records must not redownload."),
    )
    assert download_data.download(records=("100",), destination=record_dir) == record_dir
    log = (tmp_path / "download_log.csv").read_text(encoding="utf-8")
    assert "already_present" in log


def test_segmentation_excludes_edge_peaks_and_keeps_fixed_shape():
    signal = np.arange(1000, dtype=float)
    windows, peaks = segment_beats(signal, np.array([20, 200, 980]), 100)
    assert peaks.tolist() == [200]
    assert windows.shape == (1, 70)
    assert windows[0, 25] == signal[200]


def test_feature_extraction_returns_finite_morphology_and_rr_features():
    features = extract_features(np.sin(np.linspace(0, 2 * np.pi, 252)), 0.8, 1.1)
    assert features.shape == (137,)
    assert np.isfinite(features).all()
    missing_rr = extract_features(np.zeros(40))
    assert np.isnan(missing_rr[-1])


def test_prediction_with_fitted_model(tmp_path, monkeypatch):
    from joblib import dump
    from src import predict as predict_module

    training = np.vstack([
        extract_features(np.sin(np.linspace(0, 2 * np.pi, 252)) + offset, 0.8, 0.9)
        for offset in (0.0, 0.1, 1.0, 1.1)
    ])
    model = DummyClassifier(strategy="most_frequent").fit(training, ["N", "N", "V", "V"])
    path = tmp_path / "model.joblib"
    dump(model, path)
    fs = 360
    signal = np.zeros(fs * 4)
    for position in range(fs // 2, len(signal) - fs // 2, fs):
        signal[position:position + 3] = [1.0, 3.0, 1.0]
    monkeypatch.setattr(
        predict_module, "detect_candidate_peaks",
        lambda _signal, _fs: np.array([180, 540, 900]),
    )
    filtered, peaks, predicted, confidence = predict_beats(signal, fs, path)
    assert len(peaks) > 0
    assert len(predicted) == len(peaks)
    assert confidence.shape[0] == len(peaks)
    assert filtered.shape == signal.shape


def test_xqrs_detector_uses_wfdb_processing(monkeypatch):
    from src import predict as predict_module

    observed = {}

    def fake_xqrs(sig, fs, verbose):
        observed.update({"signal_size": len(sig), "fs": fs, "verbose": verbose})
        return [360, 720]

    monkeypatch.setattr(predict_module.processing, "xqrs_detect", fake_xqrs)
    peaks = detect_candidate_peaks(np.zeros(3600), 360)
    assert peaks.tolist() == [360, 720]
    assert observed == {"signal_size": 3600, "fs": 360, "verbose": False}


def test_signal_quality_rejects_nan_and_warns_on_short_record():
    bad = assess_signal_quality(np.array([0.0, np.nan]), 360)
    assert not bad["acceptable"]
    time_axis = np.arange(360 * 4) / 360
    short = assess_signal_quality(np.sin(2 * np.pi * time_axis), 360)
    assert short["acceptable"]
    assert any("10 seconds" in item for item in short["warnings"])


def test_evaluation_metrics_specificity_confusion_and_fp_rate():
    output = calculate_metrics(["N", "N", "V", "S"], ["N", "V", "V", "N"])
    assert output["n_beats"] == 4
    assert output["confusion_matrix"][0][0] == 1
    assert output["per_class"]["N"]["specificity"] == pytest.approx(0.5)
    assert output["per_class"]["V"]["false_positives_per_100_beats"] == pytest.approx(25.0)
    assert 0 <= output["macro_f1"] <= 1
    assert output["weighted_f1"] >= 0


def test_patient_bootstrap_returns_group_level_intervals():
    y_true = np.array(["N", "V", "N", "S", "N", "V"])
    y_pred = np.array(["N", "V", "S", "S", "N", "N"])
    groups = np.array(["r1", "r1", "r2", "r2", "r3", "r3"])
    intervals = patient_bootstrap_confidence_intervals(
        y_true, y_pred, groups, n_resamples=30, seed=42
    )
    assert intervals["available"]
    assert intervals["n_groups"] == 3
    assert intervals["unit"] == "record/patient group"
    assert len(intervals["intervals"]["macro_f1"]) == 2


def test_ds1_ds2_patient_groups_do_not_overlap():
    validate_patient_split()
    assert set(DS1_RECORDS).isdisjoint(DS2_RECORDS)
    with pytest.raises(ValueError, match="202"):
        validate_patient_split(("201",), ("202",))


def test_leakage_demo_splits_reveal_record_overlap():
    labels = np.tile(np.array(["N", "V"]), 50)
    groups = np.repeat(np.array([f"record-{i}" for i in range(10)]), 10)
    train_beats, test_beats = create_split_indices(labels, groups, "beat_wise")
    assert set(groups[train_beats]) & set(groups[test_beats])
    train_patients, test_patients = create_split_indices(labels, groups, "patient_wise")
    assert set(groups[train_patients]).isdisjoint(groups[test_patients])
