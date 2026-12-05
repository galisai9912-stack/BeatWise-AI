"""Train a baseline and tuned patient-independent Random Forest using DS1 only."""

import json
from collections import Counter

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from config import (
    CLASSES, DS1_RECORDS, MITDB_DIR, MODEL_DIR, RESULTS_DIR, SEED,
    validate_patient_split,
)
from src.data_loader import build_dataset
from src.feature_extraction import feature_names
from src.beat_extraction import ANNOTATION_MAP


def refresh_saved_metadata():
    """Upgrade metadata beside an existing model without refitting that model."""
    metadata_path = MODEL_DIR / "training_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError("Training metadata is missing; train the model first.")
    validate_patient_split()
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    metadata.update({
        "patient_grouping": "Established DS1/DS2 inter-patient split; records 201/202 are one subject and 202 is excluded.",
        "cv": metadata.get("cv", {
            "strategy": "GroupKFold", "n_splits": 3, "group_unit": "record/patient"
        }),
        "estimator": "RandomForestClassifier",
        "class_weight": "balanced_subsample",
        "feature_names": feature_names(),
        "annotation_mapping": ANNOTATION_MAP,
        "feature_notes": {
            "previous_rr_seconds": "Uses the preceding annotated beat interval.",
            "following_rr_seconds": "Uses the following annotated beat interval; offline benchmark feature, unavailable until the next beat is observed.",
            "following_to_previous_rr_ratio": "Uses the following annotated beat interval; offline benchmark feature, not suitable for zero-latency prediction.",
        },
    })
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    with (MODEL_DIR / "class_mapping.json").open("w", encoding="utf-8") as handle:
        json.dump(ANNOTATION_MAP, handle, indent=2)
    return metadata


def train():
    validate_patient_split()
    if not all((MITDB_DIR / f"{record}.hea").exists() for record in DS1_RECORDS):
        raise FileNotFoundError("DS1 data is incomplete. Run: python -m src.download_data")
    features, labels, groups, data_summary = build_dataset(DS1_RECORDS)
    if len(set(labels)) < 2:
        raise ValueError("Training data must contain at least two mapped beat categories.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(features, labels)

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1
        )),
    ])
    parameter_space = {
        "classifier__n_estimators": [100, 150],
        "classifier__max_depth": [None, 24],
        "classifier__min_samples_leaf": [1, 2],
        "classifier__max_features": ["sqrt", 0.7],
    }
    group_count = len(np.unique(groups))
    if group_count < 2:
        raise ValueError("At least two DS1 records are needed for grouped CV tuning.")
    cv = GroupKFold(n_splits=min(3, group_count))
    search = RandomizedSearchCV(
        pipeline, parameter_space, n_iter=2, scoring="f1_macro",
        cv=cv, random_state=SEED, n_jobs=1, refit=True, verbose=1,
        error_score="raise",
    )
    search.fit(features, labels, groups=groups)
    joblib.dump(search.best_estimator_, MODEL_DIR / "beatwise_rf.joblib")
    joblib.dump(baseline, MODEL_DIR / "baseline.joblib")
    metadata = {
        "seed": SEED,
        "training_records": list(DS1_RECORDS),
        "held_out_records": "DS2 (evaluation only; not accessed during training)",
        "patient_grouping": "Established DS1/DS2 inter-patient split; records 201/202 are one subject and 202 is excluded.",
        "n_training_beats": int(len(labels)),
        "class_distribution_after_processing": {
            category: int(Counter(labels)[category]) for category in CLASSES
        },
        "class_distribution_before_edge_exclusion": data_summary["before_edge_exclusion"],
        "class_distribution_after_edge_exclusion": data_summary["after_edge_exclusion"],
        "channel_choices": data_summary["channel_choices"],
        "best_parameters": search.best_params_,
        "best_grouped_cv_macro_f1": float(search.best_score_),
        "cv_group_count": int(group_count),
        "cv": {"strategy": "GroupKFold", "n_splits": min(3, group_count),
               "group_unit": "record/patient"},
        "estimator": "RandomForestClassifier",
        "class_weight": "balanced_subsample",
        "feature_names": feature_names(),
        "annotation_mapping": ANNOTATION_MAP,
        "feature_notes": {
            "previous_rr_seconds": "Uses the preceding annotated beat interval.",
            "following_rr_seconds": "Uses the following annotated beat interval; offline benchmark feature, unavailable until the next beat is observed.",
            "following_to_previous_rr_ratio": "Uses the following annotated beat interval; offline benchmark feature, not suitable for zero-latency prediction.",
        },
    }
    with (MODEL_DIR / "training_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    with (MODEL_DIR / "class_mapping.json").open("w", encoding="utf-8") as handle:
        json.dump(ANNOTATION_MAP, handle, indent=2)
    print(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    train()
