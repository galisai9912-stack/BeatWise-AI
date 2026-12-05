"""Shared project configuration and reproducibility constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_MITDB_DIR = RAW_DATA_DIR / "mitdb"
LEGACY_MITDB_DIR = DATA_DIR / "mitdb"
# Keep an already-downloaded earlier workspace usable without copying raw data.
MITDB_DIR = (
    RAW_MITDB_DIR if any(RAW_MITDB_DIR.glob("*.hea"))
    else LEGACY_MITDB_DIR if any(LEGACY_MITDB_DIR.glob("*.hea"))
    else RAW_MITDB_DIR
)
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
DS1_RECORDS = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
)
DS2_RECORDS = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233",
    "234",
)
CLASSES = ("N", "S", "V", "F")
CLASS_NAMES = {
    "N": "Normal and bundle-branch",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion",
}

# MIT-BIH records conventionally use MLII as channel 0; select it by signal name
# when available, otherwise use the first channel and record that decision.
PREFERRED_CHANNEL = "MLII"
LOW_CUT_HZ = 0.5
HIGH_CUT_HZ = 40.0
POWERLINE_HZ = 60.0
WINDOW_BEFORE_SEC = 0.25
WINDOW_AFTER_SEC = 0.45
MORPHOLOGY_POINTS = 128

# MIT-BIH records 201 and 202 are recordings from the same subject.
RECORD_TO_PATIENT = {"201": "subject_201_202", "202": "subject_201_202"}


def patient_id_for_record(record_id: str) -> str:
    """Map known repeat recordings to one patient group; other records are distinct."""
    return RECORD_TO_PATIENT.get(str(record_id), str(record_id))


def validate_patient_split(ds1_records=DS1_RECORDS, ds2_records=DS2_RECORDS):
    """Raise when record groups or known patient identities cross the primary split."""
    if "202" in ds2_records:
        raise ValueError("Record 202 must be excluded from primary DS2 evaluation.")
    ds1_patients = {patient_id_for_record(record) for record in ds1_records}
    ds2_patients = {patient_id_for_record(record) for record in ds2_records}
    overlap = ds1_patients & ds2_patients
    if overlap:
        raise ValueError(f"DS1/DS2 patient overlap detected: {sorted(overlap)}")
