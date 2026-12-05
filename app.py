"""BeatWise AI: patient-independent ECG research dashboard."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import CLASS_NAMES, CLASSES, MITDB_DIR, MODEL_DIR, RESULTS_DIR
from src.data_loader import get_record_ids, load_record
from src.predict import assess_signal_quality, predict_beats
from src.report import (
    evaluation_report_frame, evaluation_report_markdown, load_evaluation, metrics_frame,
)

st.set_page_config(page_title="BeatWise AI", page_icon="♥", layout="wide")
st.markdown("""
<style>
  .stApp { background: #f5f8fb; color: #172b4d; }
  [data-testid="stSidebar"] { background: #102a43; }
  [data-testid="stSidebar"] * { color: #f5f8fb; }
  .hero { padding: 1.4rem 1.7rem; border-radius: 14px; color: white;
    background: linear-gradient(110deg,#102a43,#087e8b); margin-bottom: 1rem; }
  .metric-card { background: white; border: 1px solid #dce5ed; border-radius: 12px;
    padding: 1rem; box-shadow: 0 2px 8px #102a4310; }
  .small-note { color: #52677d; font-size: .92rem; }
</style>
""", unsafe_allow_html=True)


def waveform_figure(signal, fs, peaks=None, labels=None, reference_peaks=None, limit=12):
    end = min(len(signal), int(limit * fs))
    time_axis = np.arange(end) / fs
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time_axis, y=signal[:end], name="Filtered ECG",
                             line={"color": "#087e8b", "width": 1.2}))
    if reference_peaks is not None:
        refs = np.asarray(reference_peaks)
        refs = refs[refs < end]
        fig.add_trace(go.Scatter(x=refs / fs, y=np.asarray(signal)[refs],
            mode="markers", name="Reference annotations",
            marker={"color": "#64748b", "symbol": "circle-open", "size": 8}))
    if peaks is not None and len(peaks):
        peak_array = np.asarray(peaks)
        mask = peak_array < end
        peak_array = peak_array[mask]
        pred = np.asarray(labels)[mask] if labels is not None else np.repeat("candidate", len(peak_array))
        colors = ["#d64550" if item in ("S", "V", "F") else "#25855a" for item in pred]
        fig.add_trace(go.Scatter(x=peak_array / fs, y=np.asarray(signal)[peak_array],
            mode="markers", name="Predicted beat", text=pred,
            marker={"color": colors, "size": 9, "symbol": "diamond"}))
    fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      xaxis_title="Time (seconds)", yaxis_title="Filtered amplitude",
                      legend={"orientation": "h"})
    return fig


def show_home():
    st.markdown('<div class="hero"><h1>♥ BeatWise AI</h1><p>Patient-independent ECG arrhythmia classification and clinical attention support</p></div>', unsafe_allow_html=True)
    st.subheader("Research question")
    st.write("How well can an ECG beat classifier trained on MIT-BIH DS1 generalize to unseen patients in the established DS2 inter-patient split?")
    one, two, three = st.columns(3)
    one.metric("Classes", "N · S · V · F")
    two.metric("Evaluation", "Held-out DS2 patients")
    three.metric("Purpose", "Research support")
    st.subheader("Workflow")
    st.write("1. Download MIT-BIH records → 2. filter a consistent ECG lead and map expert beat annotations → 3. train/tune on DS1 only → 4. evaluate once on held-out DS2 → 5. inspect research outputs.")
    st.info("The training/evaluation workflow uses expert-annotated beat locations. ECG Analysis may detect approximate beat candidates for an uploaded or selected trace; that detector is experimental and can miss or misplace beats.")
    st.warning("Research prototype only—not a diagnostic medical device. Classification errors, including false positives and false negatives, can occur. Do not use for diagnosis, treatment, or clinical decisions.")


def show_analysis():
    st.title("ECG Analysis")
    if not (MODEL_DIR / "beatwise_rf.joblib").exists():
        st.warning("Model not trained. Download data and run `python -m src.train` before analysis.")
    source = st.radio("Signal source", ["Downloaded MIT-BIH record", "Upload CSV"], horizontal=True)
    signal = None
    fs = 360.0
    ref_samples = None
    signal_name = ""
    if source == "Downloaded MIT-BIH record":
        available = get_record_ids()
        if not available:
            st.info("No local MIT-BIH records found. Run `python -m src.download_data`.")
            return
        record_id = st.selectbox("MIT-BIH record", available)
        signal, fs, annotation_samples, annotation_symbols, channel = load_record(
            str(MITDB_DIR / record_id)
        )
        ref_samples = annotation_samples
        signal_name = f"Record {record_id} · channel {channel['channel_name']}"
        st.caption(f"Analysis uses approximate detected candidates; circles mark expert annotation positions. Selected: {signal_name}.")
    else:
        uploaded = st.file_uploader("Upload ECG samples as CSV (one signal column or multiple named channels)", type=["csv"])
        fs = st.number_input("Sampling rate (Hz)", min_value=50.0, max_value=2000.0, value=360.0, step=10.0)
        if uploaded is None:
            st.caption("Upload a CSV with numeric ECG samples and optional named channel columns.")
            return
        frame = pd.read_csv(uploaded)
        numeric = frame.select_dtypes(include=np.number)
        if numeric.empty:
            st.error("CSV must include at least one numeric ECG column.")
            return
        preferred = next((name for name in numeric.columns if "MLII" in str(name).upper()), numeric.columns[0])
        if numeric[preferred].isna().any():
            st.error("Selected ECG column contains missing or non-numeric samples. Correct the CSV rather than compressing the signal across gaps.")
            return
        signal = numeric[preferred].to_numpy(dtype=float)
        signal_name = f"Uploaded · {preferred}"
        st.caption("For CSV uploads, only numeric samples are used. Beat detection and class predictions are experimental.")

    if signal is None:
        return
    quality = assess_signal_quality(signal, fs)
    if quality["warnings"]:
        for warning in quality["warnings"]:
            st.warning(warning)
    st.caption("Automatic inference is offline candidate detection with WFDB XQRS; no expert annotations are used to find beats. It is not a validated clinical detector.")
    try:
        filtered, peaks, predicted, confidence = predict_beats(signal, fs)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        st.error(f"Could not analyse this signal: {exc}")
        return
    st.subheader(signal_name)
    if len(peaks) == 0:
        st.warning("No candidate beat segments were available in this trace.")
        return
    labels = np.asarray(predicted, dtype=str)
    st.plotly_chart(waveform_figure(filtered, fs, peaks, labels, ref_samples),
                    use_container_width=True)
    st.caption("Open circles: reference annotation locations (MIT-BIH only). Diamonds: approximate detected candidates classified by the model. This is not fully automatic ECG interpretation.")
    confidence_values = confidence.max(axis=1) if confidence.size else np.full(len(peaks), np.nan)
    output = pd.DataFrame({
        "sample": peaks, "time_seconds": peaks / fs,
        "predicted_class": labels, "class_name": [CLASS_NAMES[item] for item in labels],
        "prediction_confidence": confidence_values,
        "attention_flag": [item in ("S", "V", "F") for item in labels],
    })
    st.dataframe(output, use_container_width=True, hide_index=True)
    st.download_button(
        "Download predictions CSV", output.to_csv(index=False).encode("utf-8"),
        file_name="beatwise_signal_predictions.csv", mime="text/csv",
    )
    st.warning("Model flags are research classifications, not diagnoses or treatment recommendations. False alarms and missed beats are possible.")


def show_results():
    st.title("Results")
    path = RESULTS_DIR / "predictions.csv"
    if not path.exists():
        st.info("No evaluation results found. Run `python -m src.evaluate` after training.")
        return
    results = pd.read_csv(path)
    counts = results["predicted"].value_counts().reindex(CLASSES, fill_value=0)
    total = len(results)
    abnormal = int(counts.reindex(["S", "V", "F"]).sum())
    first, second, third = st.columns(3)
    first.metric("Held-out annotated beats", f"{total:,}")
    second.metric("Predicted abnormal-category beats", f"{abnormal:,}")
    third.metric("Predicted N beats", f"{int(counts['N']):,}")
    class_distribution_path = RESULTS_DIR / "class_distribution.csv"
    chart = go.Figure()
    if class_distribution_path.exists():
        distribution = pd.read_csv(class_distribution_path)
        chart.add_trace(go.Bar(x=distribution["class"], y=distribution["actual_count"],
                               name="Reference labels", marker_color="#94a3b8"))
        chart.add_trace(go.Bar(x=distribution["class"],
                               y=distribution["proposed_predicted_count"],
                               name="Model predictions",
                               marker_color=["#087e8b", "#e0a526", "#d64550", "#805ad5"]))
    else:
        chart.add_trace(go.Bar(x=list(counts.index), y=counts.values,
                               marker_color=["#087e8b", "#e0a526", "#d64550", "#805ad5"]))
    chart.update_layout(title="Reference and predicted beat-class distribution",
                        xaxis_title="AAMI-inspired category", yaxis_title="Beats",
                        barmode="group")
    st.plotly_chart(chart, use_container_width=True)
    st.caption("Counts are actual saved DS2 evaluation predictions, not patient-level diagnosis.")
    available = get_record_ids()
    if available:
        selected = st.selectbox("Preview a local ECG record", available, key="result_record")
        signal, fs, annotation_samples, _, _ = load_record(str(MITDB_DIR / selected))
        from src.preprocessing import filter_ecg
        st.plotly_chart(waveform_figure(filter_ecg(signal, fs), fs,
            reference_peaks=annotation_samples), use_container_width=True)


def show_evaluation():
    st.title("Model Evaluation")
    evaluation = load_evaluation()
    if evaluation is None:
        st.info("Evaluation has not been completed. Run `python -m src.evaluate`; no scores are displayed until real DS2 evaluation outputs are saved.")
        return
    metrics = evaluation["proposed_model"]
    cols = st.columns(5)
    for col, key, label in zip(cols, ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"),
                               ("Accuracy", "Macro precision", "Macro recall", "Macro F1", "Weighted F1")):
        col.metric(label, f"{metrics[key]:.3f}")
    st.caption(f"Held-out split: {evaluation['evaluation_split']} · {metrics['n_beats']:,} annotated beats · records defined in DS2.")
    cm = pd.DataFrame(metrics["confusion_matrix"], index=CLASSES, columns=CLASSES)
    fig = go.Figure(go.Heatmap(z=cm.values, x=CLASSES, y=CLASSES,
                               colorscale="Teal", text=cm.values, texttemplate="%{text}"))
    fig.update_layout(title="Proposed model confusion matrix", xaxis_title="Predicted",
                      yaxis_title="Reference")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Per-class performance")
    per_class = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
    per_class.index.name = "Class"
    st.dataframe(per_class, use_container_width=True)
    st.subheader("False positives per 100 evaluated beats")
    fp_frame = per_class[["false_positives_per_100_beats", "support"]].copy()
    st.dataframe(fp_frame, use_container_width=True)
    intervals = evaluation.get("patient_grouped_confidence_intervals", {}).get("proposed_model", {})
    if intervals.get("available"):
        st.subheader("Patient-group bootstrap 95% confidence intervals")
        st.caption(
            f"Resampled {intervals['n_groups']} DS2 record/patient groups "
            f"{intervals['n_resamples']} times; intervals are beat-level metric uncertainty."
        )
        st.dataframe(pd.DataFrame([
            {"metric": name, "lower_95": bounds[0], "upper_95": bounds[1]}
            for name, bounds in intervals["intervals"].items()
        ]), use_container_width=True, hide_index=True)
    comparison_path = RESULTS_DIR / "baseline_comparison.csv"
    if comparison_path.exists():
        st.subheader("Baseline comparison")
        st.dataframe(pd.read_csv(comparison_path), use_container_width=True, hide_index=True)
    leakage_path = RESULTS_DIR / "leakage_demo_comparison.csv"
    if leakage_path.exists():
        st.subheader("Exploratory split comparison — not the primary evaluation")
        st.warning("The beat-wise split deliberately allows records to overlap between train and test. It demonstrates leakage risk only and is not a valid clinical estimate. The primary result remains held-out DS2.")
        st.dataframe(pd.read_csv(leakage_path), use_container_width=True, hide_index=True)
    else:
        st.caption("Optional DS1-only leakage demonstration: run `python -m src.leakage_demo`. It is exploratory and separate from held-out DS2 metrics.")
    st.caption("Specificity uses one-vs-rest counts. False positives per 100 beats is reported for every category; abnormal classes are S, V and F.")


def show_report():
    st.title("Research Report")
    st.subheader("Methodology")
    st.write("WFDB annotations provide reference R-peak locations and beat labels. Each record uses MLII when present (otherwise its first channel), a 0.5–40 Hz Butterworth bandpass, and 60 Hz notch when below Nyquist. Fixed windows span 250 ms before to 450 ms after each annotation. Morphology and adjacent RR features feed a training-fitted median imputer and class-weighted Random Forest.")
    st.subheader("Dataset and evaluation")
    st.write("MIT-BIH Arrhythmia Database, PhysioNet v1.0.0. DS1 records are used for fitting and grouped cross-validation only. Established DS2 records are reserved for held-out evaluation; record 202 is excluded. The AAMI-inspired mapping is documented in `src/beat_extraction.py`.")
    st.subheader("Actual results")
    evaluation = load_evaluation()
    if evaluation is None:
        st.info("Not yet evaluated: execute `python -m src.evaluate`. No results are fabricated or shown before then.")
    else:
        st.dataframe(pd.DataFrame.from_dict(
            evaluation["proposed_model"]["per_class"], orient="index"
        ), use_container_width=True)
        report_markdown = evaluation_report_markdown()
        st.download_button("Download evaluation report (Markdown)",
            report_markdown.encode("utf-8"), file_name="beatwise_evaluation_report.md",
            mime="text/markdown")
        class_report = evaluation_report_frame()
        st.download_button("Download class-wise metrics CSV",
            class_report.to_csv(index=False).encode("utf-8"),
            file_name="beatwise_classification_report.csv", mime="text/csv")
        flattened_metrics = metrics_frame()
        st.download_button("Download all metrics CSV",
            flattened_metrics.to_csv(index=False).encode("utf-8"),
            file_name="beatwise_metrics.csv", mime="text/csv")
        for filename, label, mime in (
            ("predictions.csv", "Download DS2 predictions CSV", "text/csv"),
            ("confusion_matrix.png", "Download confusion-matrix PNG", "image/png"),
        ):
            file_path = RESULTS_DIR / filename
            if file_path.exists():
                st.download_button(label, file_path.read_bytes(),
                    file_name=filename, mime=mime)
    st.subheader("Limitations")
    st.write("MIT-BIH is a small, historical dataset and results may not generalize to contemporary devices, populations, leads, or acquisition conditions. Beat windows are centered on expert annotations during the benchmark; uploaded-signal candidate detection is a separate, unvalidated step. Class imbalance and patient/device shift can affect performance. This system is not a medical device and does not provide diagnosis or treatment advice.")
    st.caption("Dataset attribution: MIT-BIH Arrhythmia Database, PhysioNet. Goldberger et al., Circulation 101(23), e215–e220 (2000), doi:10.1161/01.CIR.101.23.e215.")

def show_about():
    st.title("About and Limitations")
    st.subheader("Intended purpose")
    st.write("BeatWise AI is a student research prototype for exploring annotated ECG beat classification and model evaluation. It may help researchers inspect beat-level model outputs; it does not prioritize or diagnose real patients.")
    st.subheader("Who may benefit")
    st.write("Biomedical engineering and machine-learning students, researchers, and educators may use the reproducible pipeline to study patient-independent evaluation, class imbalance, and ECG signal processing.")
    st.subheader("Who could be harmed")
    st.write("A patient or clinician could be harmed if model outputs are mistaken for a diagnosis or trusted as a reliable detector. The held-out DS2 experiment missed nearly all S beats and every F beat. The upload workflow's candidate detector may also miss or misplace beats.")
    st.subheader("Limitations")
    st.markdown("""
- MIT-BIH contains a limited number of historical recordings and does not represent all patient populations or modern acquisition devices.
- Results are annotated-beat, record/patient-split classification metrics; they are not patient-level diagnostic accuracy.
- The benchmark uses expert-provided beat locations. Upload inference uses offline WFDB XQRS detection and is not end-to-end validated.
- RR features include the following beat interval, which is not available at zero latency.
- False positives and false negatives are possible. Human review is essential; do not make treatment decisions from these outputs.
""")
    st.subheader("Dataset and software attribution")
    st.write("MIT-BIH Arrhythmia Database, PhysioNet v1.0.0. WFDB is used for reading records and XQRS candidate detection. See the project README for the full dataset citation and software stack.")


PAGES = {
    "Home": show_home,
    "ECG Analysis": show_analysis,
    "Results": show_results,
    "Model Evaluation": show_evaluation,
    "Research Report": show_report,
    "About and Limitations": show_about,
}
with st.sidebar:
    st.markdown("## ♥ BeatWise AI")
    st.caption("ECG research dashboard")
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.markdown("---")
    st.caption("Research prototype · Not for clinical use")
PAGES[page]()
