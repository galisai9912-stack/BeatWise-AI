# BeatWise AI

**Patient-Independent ECG Arrhythmia Classification and Clinical Attention Support**

## 🚀 Live Demo

Try BeatWise AI here:

👉 https://beatwise-ai.streamlit.app

**Note:** This is a research prototype and is not intended for clinical diagnosis.

## Abstract

BeatWise AI is a reproducible research pipeline and dashboard for classifying annotated ECG heartbeat segments into four AAMI-inspired categories: N (normal and bundle-branch), S (supraventricular ectopic), V (ventricular ectopic), and F (fusion). It trains on MIT-BIH DS1 and reserves DS2 for patient-independent evaluation. The project includes WFDB data access, filtering, annotation mapping, morphology/RR feature extraction, grouped training-only tuning, saved metrics, tests, and an interactive Streamlit interface.

## Problem and objectives

The research question is whether a conventional class-weighted Random Forest can generalize from DS1 to the held-out patients in DS2. The workflow compares it with a majority-class baseline and reports macro metrics, one-vs-rest specificity, false positives per 100 beats, and confusion matrices. Predictions are research classifications only, not patient diagnoses.

## Intended users and proposed solution

The intended users are biomedical engineering and machine-learning students, researchers, and educators studying ECG signal processing, class imbalance, and patient-independent evaluation. The healthcare problem motivating the research is that arrhythmia review is resource-intensive and beat categories are imbalanced; a model could support research into prioritizing signals for human review, but this implementation is not validated for clinical triage. It must not be used to prioritize care or replace a clinician.

The application combines a reproducible annotated-beat benchmark with an explicitly separate upload-analysis path. The benchmark uses expert beat locations to isolate classification performance. Uploads use WFDB XQRS for approximate R-peak candidates and are for software demonstration only; detector and classifier performance are not established end-to-end.

## Architecture

```text
BeatWise-AI/
  app.py, config.py
  src/       download, WFDB loading, preprocessing, segmentation, features,
             DS1-only training, DS2 evaluation, XQRS prediction, report helpers
  models/    trained Joblib estimators and training metadata (generated)
  data/      local WFDB records (generated; excluded from Git)
  results/   real evaluation artifacts (generated)
  tests/     focused unit and integration tests
```

### Methods

- Signal lead: choose the channel whose signal name contains **MLII**. If absent, use channel 0 and preserve the channel choice in training/evaluation metadata.
- Filtering: conditional 60 Hz notch (Q=30) followed by a fourth-order 0.5–40 Hz Butterworth bandpass, with the upper limit reduced below Nyquist for lower sample rates.
- Beat segments: annotation-centered windows from 250 ms before to 450 ms after the reference beat. Segments crossing record boundaries are excluded.
- AAMI-inspired MIT-BIH mapping: N = `N, L, R, e, j`; S = `A, a, J, S`; V = `V, E`; F = `F`. Paced, unknown, non-beat, and unsupported symbols are excluded.
- Features: resampled normalized beat morphology, amplitude and derivative summaries, and adjacent RR intervals/ratio. Median imputation is inside the training pipeline, so its statistics are fit using DS1 only.
- The feature vector has 137 columns: 128 resampled morphology points and 9 summary/RR features. The following-RR interval and following-to-previous ratio use the next annotated/detected beat; they are valid only for this offline analysis mode and are not zero-latency features.
- Training: fixed random seed 42. A most-frequent `DummyClassifier` is the baseline. The proposed class-weighted Random Forest is tuned with grouped cross-validation on DS1 records only; DS2 is never loaded by the training command.
- Patient separation: the established DS1/DS2 lists are disjoint. Records 201 and 202 are known same-subject recordings; 202 is explicitly excluded from the primary DS2 test. The pipeline validates the split before training/evaluation and reports record groups as the bootstrap unit.
- Evaluation: held-out evaluation on the established DS2 list. Metrics include weighted F1, per-class metrics, one-vs-rest specificity, false positives per 100 evaluated beats, and percentile 95% confidence intervals from patient/record-group bootstrap resampling. Outputs are produced only from actual records and model predictions; failures stop with an explicit error.
- Dashboard uploads: numeric CSV columns and sampling rate (50–2000 Hz) are accepted. Missing values are rejected rather than removed, so timestamps are not silently compressed. WFDB XQRS detects approximate candidates; the page surfaces signal-quality warnings. This remains exploratory and is not equivalent to the annotation-centered benchmark.
- Dataset downloads are idempotent and append statuses to `data/download_log.csv`. New downloads use `data/raw/mitdb`; an already-present earlier `data/mitdb` dataset remains supported without being copied or downloaded again.

## Dataset attribution

MIT-BIH Arrhythmia Database, PhysioNet, version 1.0.0: <https://physionet.org/content/mitdb/1.0.0/>. Please cite: Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals.* Circulation. 2000;101(23):e215–e220. doi:10.1161/01.CIR.101.23.e215.

The dataset is copyrighted by its contributors and distributed under the terms stated by PhysioNet. Review and comply with the dataset's current terms before use or redistribution.

## Installation and execution (Windows PowerShell)

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the venv interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the DS1 and DS2 WFDB records:

```powershell
python -m src.download_data
```

Train the baseline and tuned model using DS1 only:

```powershell
python -m src.train
```

Evaluate once on held-out DS2 and write the actual outputs to `results/`:

```powershell
python -m src.evaluate
```

Run focused tests:

```powershell
python -m pytest -q
```

Optional: run the explicitly exploratory DS1 beat-wise versus patient-wise split demonstration:

```powershell
python -m src.leakage_demo
```

This fits fixed, pre-specified model settings on DS1 only and writes a separate `results/leakage_demo.json` and `results/leakage_demo_comparison.csv`. Beat-wise results are deliberately labelled as a leakage demonstration because the same record/patient can occur in both partitions. The primary scientific result remains held-out DS2; this experiment must not be interpreted as clinical performance.

The completed exploratory run produced beat-wise DS1 macro F1 **0.9082** (10,199 test beats; all 22 records overlapped between train/test) and patient-wise DS1 holdout macro F1 **0.3429** (11,001 beats; 17 training and 5 held-out records, with no record overlap). This is a deliberately simplified, single fixed-parameter comparison, not a controlled estimate of the effect of leakage: the two holdouts have different patient/class composition, and the patient-wise holdout contains only one F beat. The reported primary test remains DS2 macro F1 **0.4754**.

Launch the dashboard:

```powershell
streamlit run app.py
```

## Evaluation results

Executed on the 21 held-out DS2 records: 47,550 edge-valid annotated beats. These are beat-level results, not patient-level diagnosis results.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline | 0.8871 | 0.2218 | 0.2500 | 0.2350 | 0.8340 |
| Tuned class-weighted Random Forest | 0.9436 | 0.6297 | 0.4712 | 0.4754 | 0.9226 |

| Class | Precision | Recall | F1 | Specificity | False positives / 100 beats |
|---|---:|---:|---:|---:|---:|
| N | 0.9439 | 0.9964 | 0.9694 | 0.5346 | 5.2555 |
| S | 0.6000 | 0.0017 | 0.0034 | 1.0000 | 0.0042 |
| V | 0.9749 | 0.8866 | 0.9287 | 0.9984 | 0.1535 |
| F | 0.0000 | 0.0000 | 0.0000 | 0.9977 | 0.2271 |

Patient-group bootstrap 95% confidence intervals (500 resamples, 21 DS2 record/patient groups) for the proposed model are:

| Metric | 95% interval |
|---|---:|
| Accuracy | 0.8874–0.9845 |
| Macro F1 | 0.4535–0.4935 |
| Weighted F1 | 0.8406–0.9829 |
| N F1 | 0.9363–0.9918 |
| S F1 | 0.0000–0.0480 |
| V F1 | 0.8375–0.9565 |
| F F1 | 0.0000–0.0000 |

These intervals resample whole DS2 record/patient groups, not individual beats; the unit of reported classification analysis remains the annotated beat. They reflect only the 21 evaluation groups and do not establish clinical generalizability.

The very low S recall and zero F recall mean this model misses nearly all supraventricular ectopic and fusion beats in this held-out evaluation. Its aggregate accuracy must not obscure this failure; it is not suitable for clinical use. Exact full-precision values, confidence intervals, class supports, confusion matrices, data distributions, baseline comparison, and per-beat predictions are in `results/metrics.json` and the accompanying CSV/PNG files. These artifacts are generated only by a successful real dataset run.

Generated evaluation files include `metrics.json`, `classification_report.csv`, `predictions.csv`, `confusion_matrix.png`, `model_comparison.csv`, `class_distribution.csv`, and detailed per-model confusion-matrix/per-class CSVs. The app allows report, metrics, predictions, and confusion-matrix downloads.

## Safety and limitations

This is a research prototype, not a diagnostic medical device. It does not diagnose a patient or recommend treatment. False positives and false negatives can occur. The annotated-beat benchmark uses expert-provided beat locations, while uploaded ECG inference depends on a separate approximate peak detector; therefore the benchmark does not establish end-to-end ECG interpretation performance. MIT-BIH is small and historical, and findings may not generalize to other populations, devices, leads, or acquisition conditions. Class imbalance and patient/device shift remain important limitations.

## Reproducibility

Record lists and random seed are centralized in `config.py`. Dataset records and trained model artifacts remain local and are excluded from Git. Grouped cross-validation uses record IDs as groups. Training metadata records selected parameters, class distributions, channel choices, and grouped CV score. The final held-out DS2 metrics are persisted separately from training.

## Who benefits and who could be harmed

Students and researchers may benefit from inspecting the end-to-end workflow and seeing how patient-independent testing differs conceptually from a beat-wise split. A patient could be harmed if model outputs are mistaken for a reliable arrhythmia detector; the especially poor held-out S and F recall makes that risk explicit. No care prioritization or treatment decision should be based on this project.

## Future work (one month)

1. Investigate S/F class representation and annotation mapping with domain-expert review; do not tune against DS2.
2. Compare carefully specified morphology features and training-only class-imbalance strategies using patient-grouped DS1 validation.
3. Validate preprocessing, candidate detection, and signal-quality rules on additional publicly available, appropriately licensed datasets.
4. Report uncertainty and subgroup performance at patient-level with a larger cohort, then conduct prospective clinical validation before considering any workflow use.
5. Improve provenance and user-study the dashboard with clinicians; retain human oversight and safety review.

## Hackathon demo

See [HACKATHON_SUBMISSION.md](./HACKATHON_SUBMISSION.md) for a submission summary and a timed 2–3 minute demo script. The first minute opens the live dashboard, loads a MIT-BIH recording, and shows its waveform plus candidate beat classifications.

## 📊 Model Evaluation

The model was evaluated using the MIT-BIH Arrhythmia Database with a patient-independent evaluation strategy.

- **Training and tuning:** DS1
- **Testing:** Held-out DS2
- **Evaluated beats:** 47,550
- **Model:** Class-weighted Random Forest

### Performance Results

| Metric | Random Forest | Majority Baseline |
|---|---:|---:|
| Accuracy | 94.36% | 88.71% |
| Macro F1-score | 47.54% | 23.50% |

### Important Findings

- The proposed model outperformed the majority baseline in accuracy and macro F1-score.
- Performance across minority arrhythmia classes remains limited.
- S-class recall: 0.17%
- F-class recall: 0%

### Limitations

The model has limited sensitivity for certain minority heartbeat classes. High overall accuracy does not indicate reliable detection of every arrhythmia class.

BeatWise AI is an experimental research prototype intended for educational and research support only. It is not validated for clinical diagnosis or medical decision-making.