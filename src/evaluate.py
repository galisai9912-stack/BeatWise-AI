"""Evaluate saved models exclusively on the held-out DS2 records."""

import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from config import CLASSES, DS2_RECORDS, MODEL_DIR, RESULTS_DIR, SEED, validate_patient_split
from src.data_loader import build_dataset


def calculate_metrics(y_true, y_pred, labels=CLASSES):
    """Compute global, per-class, specificity, and false-positive-rate metrics."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    per_precision, per_recall, per_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    total = int(matrix.sum())
    per_class = {}
    for index, label in enumerate(labels):
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        tn = total - tp - fn - fp
        per_class[label] = {
            "precision": float(per_precision[index]),
            "recall": float(per_recall[index]),
            "f1": float(per_f1[index]),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "support": int(support[index]),
            "false_positives": fp,
            "false_positives_per_100_beats": float(fp / total * 100) if total else 0.0,
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )[0]),
        "macro_recall": float(precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )[1]),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels,
                                      average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "labels": list(labels),
        "n_beats": total,
        "missing_classes_in_reference": [
            label for index, label in enumerate(labels) if support[index] == 0
        ],
    }


def patient_bootstrap_confidence_intervals(y_true, y_pred, groups, labels=CLASSES,
                                           n_resamples=500, seed=SEED):
    """Percentile CIs by resampling whole held-out record/patient groups."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        return {"available": False, "reason": "At least two independent groups are required."}
    indices_by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    values = {key: [] for key in ("accuracy", "macro_f1", "weighted_f1")}
    values.update({f"{label}_f1": [] for label in labels})
    for _ in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=unique_groups.size, replace=True)
        indices = np.concatenate([indices_by_group[group] for group in sampled_groups])
        metrics = calculate_metrics(y_true[indices], y_pred[indices], labels)
        for key in values:
            if key.endswith("_f1") and key not in ("macro_f1", "weighted_f1"):
                value = metrics["per_class"][key[:-3]]["f1"]
            else:
                value = metrics[key]
            values[key].append(value)
    intervals = {
        key: [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]
        for key, samples in values.items()
    }
    return {
        "available": True,
        "method": "Percentile bootstrap resampling whole DS2 record/patient groups",
        "unit": "record/patient group",
        "n_groups": int(unique_groups.size),
        "n_resamples": int(n_resamples),
        "confidence_level": 0.95,
        "seed": seed,
        "intervals": intervals,
        "note": "The established DS1/DS2 split treats these records as patient-disjoint; 201/202 are a known same-subject pair.",
    }


def _write_evaluation_outputs(output, y_true, groups, predictions, baseline_predictions):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    rows = []
    comparison = []
    for name, display, metrics in (
        ("baseline", "Majority-class DummyClassifier", output["baseline"]),
        ("proposed_model", "Tuned class-weighted Random Forest", output["proposed_model"]),
    ):
        comparison.append({"model": display, **{
            key: metrics[key] for key in (
                "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"
            )}})
        for category, values in metrics["per_class"].items():
            rows.append({"model": display, "class": category, **values})
        for aggregate in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
            rows.append({"model": display, "class": aggregate,
                         "score": metrics[aggregate], "support": metrics["n_beats"]})
        matrix = pd.DataFrame(metrics["confusion_matrix"], index=CLASSES, columns=CLASSES)
        matrix.to_csv(RESULTS_DIR / f"{'proposed' if name == 'proposed_model' else 'baseline'}_confusion_matrix.csv",
                      index_label="actual")
        pd.DataFrame.from_dict(metrics["per_class"], orient="index").rename_axis(
            "class"
        ).to_csv(RESULTS_DIR / f"{'proposed' if name == 'proposed_model' else 'baseline'}_per_class_metrics.csv")

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "classification_report.csv", index=False)
    comparison_frame = pd.DataFrame(comparison)
    comparison_frame.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    comparison_frame.to_csv(RESULTS_DIR / "baseline_comparison.csv", index=False)
    pd.DataFrame({
        "class": CLASSES,
        "actual_count": [int(np.sum(np.asarray(y_true) == category)) for category in CLASSES],
        "proposed_predicted_count": [
            int(np.sum(np.asarray(predictions) == category)) for category in CLASSES
        ],
        "baseline_predicted_count": [
            int(np.sum(np.asarray(baseline_predictions) == category)) for category in CLASSES
        ],
    }).to_csv(RESULTS_DIR / "class_distribution.csv", index=False)
    pd.DataFrame({
        "record": groups, "actual": y_true, "predicted": predictions,
        "baseline_prediction": baseline_predictions,
    }).to_csv(RESULTS_DIR / "predictions.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, title, metrics in zip(
        axes, ("Majority-class baseline", "Tuned Random Forest"),
        (output["baseline"], output["proposed_model"])
    ):
        image = axis.imshow(metrics["confusion_matrix"], cmap="Blues")
        axis.set(title=title, xlabel="Predicted class", ylabel="Reference class",
                 xticks=range(len(CLASSES)), yticks=range(len(CLASSES)),
                 xticklabels=CLASSES, yticklabels=CLASSES)
        for row_index, row in enumerate(metrics["confusion_matrix"]):
            for col_index, count in enumerate(row):
                axis.text(col_index, row_index, str(count), ha="center", va="center")
    figure.colorbar(image, ax=axes.ravel().tolist(), label="Beats")
    figure.subplots_adjust(wspace=0.35, bottom=0.18)
    figure.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def evaluate(n_bootstrap=500):
    validate_patient_split()
    model_path = MODEL_DIR / "beatwise_rf.joblib"
    baseline_path = MODEL_DIR / "baseline.joblib"
    if not model_path.exists() or not baseline_path.exists():
        raise FileNotFoundError("Trained model files are missing. Run: python -m src.train")
    features, y_true, groups, data_summary = build_dataset(DS2_RECORDS)
    model, baseline = joblib.load(model_path), joblib.load(baseline_path)
    predictions = model.predict(features)
    baseline_predictions = baseline.predict(features)
    proposed_metrics = calculate_metrics(y_true, predictions)
    baseline_metrics = calculate_metrics(y_true, baseline_predictions)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = {"evaluation_split": "DS2", "records": list(DS2_RECORDS),
              "proposed_model": proposed_metrics, "baseline": baseline_metrics,
              "class_distribution_before_edge_exclusion": data_summary["before_edge_exclusion"],
              "class_distribution_after_edge_exclusion": data_summary["after_edge_exclusion"],
              "channel_choices": data_summary["channel_choices"],
              "unit_of_analysis": "annotated heartbeat",
              "patient_grouped_confidence_intervals": {
                  "proposed_model": patient_bootstrap_confidence_intervals(
                      y_true, predictions, groups, n_resamples=n_bootstrap
                  ),
                  "baseline": patient_bootstrap_confidence_intervals(
                      y_true, baseline_predictions, groups, n_resamples=n_bootstrap
                  ),
              }}
    _write_evaluation_outputs(
        output, y_true, groups, predictions, baseline_predictions
    )
    print(json.dumps(output, indent=2))
    return output


def regenerate_outputs_from_saved_predictions(n_bootstrap=500):
    """Recompute derived reports without re-reading records or retraining models."""
    prediction_path = RESULTS_DIR / "predictions.csv"
    metrics_path = RESULTS_DIR / "metrics.json"
    if not prediction_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Saved DS2 predictions and metrics are required.")
    predictions_frame = pd.read_csv(prediction_path)
    required = {"record", "actual", "predicted", "baseline_prediction"}
    if not required.issubset(predictions_frame.columns):
        raise ValueError(f"Saved predictions must contain columns: {sorted(required)}")
    y_true = predictions_frame["actual"].to_numpy()
    groups = predictions_frame["record"].to_numpy()
    predictions = predictions_frame["predicted"].to_numpy()
    baseline_predictions = predictions_frame["baseline_prediction"].to_numpy()
    with metrics_path.open(encoding="utf-8") as handle:
        prior = json.load(handle)
    output = dict(prior)
    output["proposed_model"] = calculate_metrics(y_true, predictions)
    output["baseline"] = calculate_metrics(y_true, baseline_predictions)
    output["patient_grouped_confidence_intervals"] = {
        "proposed_model": patient_bootstrap_confidence_intervals(
            y_true, predictions, groups, n_resamples=n_bootstrap
        ),
        "baseline": patient_bootstrap_confidence_intervals(
            y_true, baseline_predictions, groups, n_resamples=n_bootstrap
        ),
    }
    _write_evaluation_outputs(
        output, y_true, groups, predictions, baseline_predictions
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-saved-predictions", action="store_true",
                        help="Recompute metrics and reports from the saved genuine DS2 predictions.")
    parser.add_argument("--bootstrap-resamples", type=int, default=500)
    args = parser.parse_args()
    try:
        if args.bootstrap_resamples < 1:
            parser.error("--bootstrap-resamples must be positive.")
        if args.from_saved_predictions:
            print(json.dumps(regenerate_outputs_from_saved_predictions(
                args.bootstrap_resamples
            ), indent=2))
        else:
            evaluate(args.bootstrap_resamples)
    except Exception as exc:
        raise SystemExit(f"DS2 evaluation failed: {exc}") from exc
