# BeatWise AI — Hackathon Submission

**Hackathon:** AI for Medicine: A Global Student Hackathon on the Future of Care  
**Project:** Patient-Independent ECG Arrhythmia Classification and Clinical Attention Support

## A. Project description

BeatWise AI is a reproducible biomedical machine-learning research application for classifying ECG heartbeat segments into four AAMI-inspired classes: N, S, V, and F. It includes a WFDB-based MIT-BIH data pipeline, signal processing, a DS1-only model-training workflow, held-out DS2 evaluation, persisted outputs, and a Streamlit research dashboard.

## B. Problem statement

ECG annotation and review are time-intensive, and beat classes are highly imbalanced. This project investigates whether a conventional model trained on one patient group can classify annotated beats from a separate patient group. It does not claim to diagnose a patient or make clinical decisions.

## C. Proposed solution

The project filters a consistent ECG lead, extracts windows around expert-annotated beat locations, maps beat symbols to four categories, and trains a class-weighted Random Forest on DS1. A majority-class DummyClassifier supplies a baseline. The interface visualizes ECG and benchmark outputs, explains uncertainty and limitations, and provides evaluation downloads. Uploaded-signal candidate detection is a separate offline XQRS-based demonstration.

## D. Technical architecture

- **Dataset:** MIT-BIH Arrhythmia Database, PhysioNet v1.0.0.
- **Processing:** MLII selection (channel 0 fallback), conditional 60 Hz notch, 0.5–40 Hz bandpass, 250 ms pre-beat and 450 ms post-beat windows.
- **Features:** 128 resampled morphology points and 9 amplitude/derivative/RR summaries. Following-RR features use the subsequent beat and are not zero-latency inputs.
- **Model:** training-fitted median imputation + class-weighted RandomForestClassifier; seed 42; training-only record-grouped cross-validation.
- **Evaluation:** established inter-patient DS1/DS2 split; record 202 excluded due to same-subject relationship with 201. Patient/record-group bootstrap intervals are reported for DS2.
- **Interface:** Streamlit with Home, ECG Analysis, Results, Model Evaluation, Research Report, and About and Limitations pages.

## E. Evaluation

The final evaluation is beat-level on 47,550 edge-valid annotated beats from the 21 held-out DS2 records.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.8871 | 0.2218 | 0.2500 | 0.2350 |
| Tuned Random Forest | 0.9436 | 0.6297 | 0.4712 | 0.4754 |

Important per-class results: S recall **0.0017**, V recall **0.8866**, and F recall **0.0000**. The aggregate accuracy does not make this a clinically useful model. It misses nearly all S and F beats. Full precision metrics, classwise false-positive counts/rates, confusion matrices, and patient-group confidence intervals are generated in `results/`.

The evaluation is not patient-level diagnosis accuracy. A separate DS1-only exploratory split comparison produced beat-wise macro F1 0.9082 (10,199 test beats, all 22 records overlap) and patient-wise macro F1 0.3429 (11,001 beats, five held-out records, no overlap). This is a single fixed-parameter demonstration, not a controlled estimate: patient/class composition differs, and the patient-wise holdout has only one F beat. The beat-wise score is explicitly a leakage demonstration, not a valid clinical estimate. The primary conclusion is based on the patient-independent DS2 evaluation.

## F. Who benefits and who could be harmed

Students, educators, and biomedical AI researchers may use the project to explore signal processing, class imbalance, data leakage, and independent testing. A patient could be harmed if model predictions or candidate detections are misinterpreted as reliable medical findings. The low S/F recall makes this risk especially material.

## G. Limitations

- Small, historical dataset with limited demographic/device diversity.
- Benchmark beats are centered on expert annotation locations and do not test end-to-end ECG interpretation.
- Upload inference uses XQRS and has not been validated as a complete candidate-detection/classification system.
- Following-RR features require observing a subsequent beat.
- S/F recall is inadequate; false negatives and false positives are possible.
- No clinical, prospective, or external-dataset validation has been performed.

## H. What we would do with another month

1. Review class mapping and error cases with ECG domain experts.
2. Compare candidate features and class-imbalance methods using DS1-only patient-grouped validation.
3. Validate signal quality and candidate-detection workflow on additional public datasets with appropriate permissions.
4. Recruit a larger cohort for patient-level confidence intervals and subgroup evaluation.
5. Conduct usability and safety reviews; only consider clinical workflow research after independent prospective validation.

## I. Dataset and software attribution

MIT-BIH Arrhythmia Database, PhysioNet version 1.0.0: <https://physionet.org/content/mitdb/1.0.0/>.  
Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals.* Circulation. 2000;101(23):e215–e220. doi:10.1161/01.CIR.101.23.e215.  
Software uses WFDB, NumPy, Pandas, SciPy, scikit-learn, Matplotlib, Plotly, Streamlit, Joblib, and pytest. Dataset terms must be followed; raw records are not included in the repository.

## J. Two-to-three-minute demo script

### 0:00–0:25 — Opening

Open the running Streamlit app at `http://localhost:8501`. On Home, identify the research question: generalization from DS1 to unseen DS2 patients. Point out the four classes and the research-only disclaimer.

### 0:25–1:05 — ECG signal and candidate classifications

Open **ECG Analysis**, select downloaded MIT-BIH record `100`, and show the filtered waveform. Explain that diamonds mark XQRS-detected candidate beats and class colors show research-model predictions. Open circles are expert annotations shown as reference positions, not used to detect beats. Show the candidate table and confidence values. State that uploaded-signal inference is an experimental offline workflow.

### 1:05–1:40 — Results and held-out evaluation

Open **Results** to show the number of annotated DS2 beats and reference-vs-predicted class distribution. Open **Model Evaluation** and compare the baseline and Random Forest. Emphasize that the evaluation is a patient-independent, beat-level test.

### 1:40–2:10 — Confusion matrix and limitations

Walk through the confusion matrix and S/F rows. Explicitly say S recall is approximately 0.0017 and F recall is 0; high accuracy is not adequate evidence of safety. Mention the patient-group bootstrap intervals.

### 2:10–2:35 — Report and safety

Open **Research Report** to show methodology and download options, then **About and Limitations**. Close by stating that this is not a medical device, not for diagnosis or treatment, and requires expert human review; no clinical-use claims are made.
