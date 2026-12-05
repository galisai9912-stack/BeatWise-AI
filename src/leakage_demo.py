"""Exploratory comparison of beat-wise leakage and patient-grouped validation on DS1."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

from config import DS1_RECORDS, MITDB_DIR, RESULTS_DIR, SEED
from src.data_loader import build_dataset
from src.evaluate import calculate_metrics


def create_split_indices(labels, groups, strategy="beat_wise"):
    """Create one split and return indices; patient-wise split has disjoint groups."""
    indices = np.arange(len(labels))
    if strategy == "beat_wise":
        return train_test_split(
            indices, test_size=0.2, random_state=SEED, stratify=labels
        )
    if strategy == "patient_wise":
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        return next(splitter.split(indices, labels, groups))
    raise ValueError(f"Unknown split strategy: {strategy}")


def run_leakage_demo():
    """Fit the same RF recipe on two DS1 splits; never uses DS2 or claims clinical validity."""
    if not all((MITDB_DIR / f"{record}.hea").exists() for record in DS1_RECORDS):
        raise FileNotFoundError("DS1 data is incomplete. Run: python -m src.download_data")
    features, labels, groups, _ = build_dataset(DS1_RECORDS)
    # Fixed before split creation; do not tune against either demonstration holdout.
    classifier_parameters = {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
    }
    results = {}
    for strategy in ("beat_wise", "patient_wise"):
        train_indices, test_indices = create_split_indices(labels, groups, strategy)
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                **classifier_parameters, class_weight="balanced_subsample",
                random_state=SEED, n_jobs=-1,
            )),
        ])
        model.fit(features[train_indices], labels[train_indices])
        predicted = model.predict(features[test_indices])
        metrics = calculate_metrics(labels[test_indices], predicted)
        train_groups = set(groups[train_indices])
        test_groups = set(groups[test_indices])
        results[strategy] = {
            "metrics": metrics,
            "n_train_beats": int(len(train_indices)),
            "n_test_beats": int(len(test_indices)),
            "n_train_records": int(len(train_groups)),
            "n_test_records": int(len(test_groups)),
            "record_overlap": sorted(train_groups & test_groups),
            "valid_patient_independent_estimate": strategy == "patient_wise",
            "warning": (
                "Exploratory leakage demonstration only: beats from the same records "
                "can appear in both train and test sets. Not a clinical estimate."
                if strategy == "beat_wise" else
                "DS1 patient-group holdout for methodological comparison; primary "
                "reported test remains held-out DS2."
            ),
        }
    output = {
        "experiment": "Exploratory beat-wise versus patient-wise split demonstration",
        "dataset": "DS1 only",
        "seed": SEED,
        "unit_of_analysis": "annotated heartbeat",
        "model_parameters": classifier_parameters,
        "beat_wise": results["beat_wise"],
        "patient_wise": results["patient_wise"],
        "interpretation": (
            "Beat-wise performance is an exploratory leakage demonstration because "
            "records/patients overlap across partitions. It must not replace the "
            "primary held-out DS2 patient-independent evaluation."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "leakage_demo.json").open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    pd.DataFrame([
        {"split": "Beat-wise (exploratory leakage demonstration)",
         **{key: results["beat_wise"]["metrics"][key]
            for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")},
         "train_test_record_overlap_count": len(results["beat_wise"]["record_overlap"])},
        {"split": "Patient-wise DS1 holdout (exploratory)",
         **{key: results["patient_wise"]["metrics"][key]
            for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")},
         "train_test_record_overlap_count": len(results["patient_wise"]["record_overlap"])},
    ]).to_csv(RESULTS_DIR / "leakage_demo_comparison.csv", index=False)
    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    run_leakage_demo()
