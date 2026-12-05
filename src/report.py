"""Build a downloadable, factual research summary from saved evaluation outputs."""

import json

import pandas as pd

from config import CLASSES, DS1_RECORDS, DS2_RECORDS, MODEL_DIR, RESULTS_DIR


def load_evaluation():
    path = RESULTS_DIR / "metrics.json"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def evaluation_report_frame():
    """Flatten actual per-class model results for CSV export."""
    evaluation = load_evaluation()
    if evaluation is None:
        return None
    rows = []
    for model_key, model_name in (("proposed_model", "Tuned Random Forest"),
                                  ("baseline", "Majority-class baseline")):
        metrics = evaluation[model_key]
        for category, values in metrics["per_class"].items():
            rows.append({"model": model_name, "class": category, **values})
    return pd.DataFrame(rows)


def metrics_frame():
    """Flatten the exact saved metrics to a compact CSV-friendly table."""
    evaluation = load_evaluation()
    if evaluation is None:
        return None
    rows = []
    for model_key, model_name in (("proposed_model", "Tuned Random Forest"),
                                  ("baseline", "Majority-class baseline")):
        metrics = evaluation[model_key]
        for metric in ("accuracy", "macro_precision", "macro_recall",
                       "macro_f1", "weighted_f1"):
            rows.append({"model": model_name, "class": "overall",
                         "metric": metric, "value": metrics[metric]})
        for category, values in metrics["per_class"].items():
            for metric, value in values.items():
                rows.append({"model": model_name, "class": category,
                             "metric": metric, "value": value})
    return pd.DataFrame(rows)


def evaluation_report_markdown():
    """Create a factual Markdown report from the persisted evaluation files."""
    evaluation = load_evaluation()
    if evaluation is None:
        return None
    metadata_path = MODEL_DIR / "training_metadata.json"
    metadata = {}
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
    proposed = evaluation["proposed_model"]
    baseline = evaluation["baseline"]
    lines = [
        "# BeatWise AI — Evaluation Report",
        "",
        "## Abstract",
        "Research pipeline for four-category ECG annotated-beat classification using "
        "MIT-BIH Arrhythmia Database. Benchmark predictions use expert-annotated beat "
        "locations; this is not end-to-end patient ECG diagnosis.",
        "",
        "## Dataset and split",
        "MIT-BIH Arrhythmia Database, PhysioNet version 1.0.0. Training records: "
        + ", ".join(DS1_RECORDS) + ". Held-out evaluation records: "
        + ", ".join(evaluation["records"]) + ".",
        "Record 202 is excluded; records 201 and 202 are known same-subject recordings. "
        "The established DS1/DS2 protocol is used for patient-independent evaluation.",
        "",
        "## Method",
        "MLII is selected when present; otherwise channel 0 is used. Filtering uses a "
        "conditional 60 Hz notch and 0.5–40 Hz Butterworth bandpass. Annotated beat "
        "windows span 250 ms before and 450 ms after each reference location. Features "
        "contain 128 normalized waveform samples and 9 summary/RR features. The "
        "following-RR feature uses the next annotated beat and is an offline benchmark "
        "feature, not a zero-latency input.",
        "A median-imputation + class-weighted Random Forest was tuned only on DS1 with "
        "record-grouped cross-validation. Random seed: "
        + str(metadata.get("seed", 42)) + ". Best parameters: `"
        + json.dumps(metadata.get("best_parameters", {}), sort_keys=True) + "`.",
        "",
        "## Results",
        f"Unit of analysis: annotated beats. DS2 beats: {proposed['n_beats']}.",
        "| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, metrics in (("Majority baseline", baseline),
                           ("Tuned Random Forest", proposed)):
        lines.append(
            f"| {label} | {metrics['accuracy']:.4f} | {metrics['macro_precision']:.4f} "
            f"| {metrics['macro_recall']:.4f} | {metrics['macro_f1']:.4f} "
            f"| {metrics['weighted_f1']:.4f} |"
        )
    lines += [
        "",
        "### Proposed model per-class results",
        "| Class | Precision | Recall | F1 | Specificity | False positives / 100 beats | Support |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for category in CLASSES:
        values = proposed["per_class"][category]
        lines.append(
            f"| {category} | {values['precision']:.4f} | {values['recall']:.4f} "
            f"| {values['f1']:.4f} | {values['specificity']:.4f} "
            f"| {values['false_positives_per_100_beats']:.4f} | {values['support']} |"
        )
    intervals = evaluation.get("patient_grouped_confidence_intervals", {}).get("proposed_model", {})
    if intervals.get("available"):
        lines += ["", "### Patient-group bootstrap 95% confidence intervals",
                  f"Method: {intervals['method']}; groups: {intervals['n_groups']}; "
                  f"resamples: {intervals['n_resamples']}."]
        for metric, bounds in intervals["intervals"].items():
            lines.append(f"- {metric}: [{bounds[0]:.4f}, {bounds[1]:.4f}]")
    lines += [
        "",
        "### Proposed model confusion matrix",
        "Rows are reference classes; columns are predicted classes in N, S, V, F order.",
        "```text",
        json.dumps(proposed["confusion_matrix"], indent=2),
        "```",
        "",
        "## Limitations and safety",
        "The model has poor S recall and zero F recall in this held-out evaluation; "
        "aggregate accuracy is not a sufficient safety measure. MIT-BIH is a small, "
        "historical dataset. Beat-level results are not patient-level diagnostic "
        "accuracy. Approximate XQRS detection for uploads is a separate workflow and "
        "has not been validated as an end-to-end system. This is a research prototype, "
        "not a medical device; false positives and false negatives are possible. "
        "Human review is required; no diagnosis or treatment advice is provided.",
        "",
        "## Reproducibility",
        f"DS1: {', '.join(DS1_RECORDS)}",
        f"DS2: {', '.join(DS2_RECORDS)}",
        "Seed 42; scikit-learn Pipeline with DS1-fitted median imputation. See training "
        "metadata and `results/metrics.json` for saved configurations and full values.",
        "",
        "## Attribution",
        "MIT-BIH Arrhythmia Database, PhysioNet v1.0.0. Goldberger AL et al. "
        "Circulation. 2000;101(23):e215–e220. doi:10.1161/01.CIR.101.23.e215.",
    ]
    return "\n".join(lines)
