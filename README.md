# Spacecraft Anomaly Detection

A reproducible, offline benchmark of machine-learning and deep-learning methods for detecting anomalies in real NASA spacecraft telemetry from the **SMAP** (Soil Moisture Active Passive) and **MSL** (Mars Science Laboratory / Curiosity) missions.

The project compares a conventional machine-learning baseline with LSTM-based forecasting and reconstruction approaches. It includes a channel-level evaluation pipeline, an automated multichannel experiment runner, a global benchmark, and an interactive Streamlit dashboard.

## Highlights

| Scope | Result |
| --- | ---: |
| Missions | 2 |
| Eligible telemetry channels | 71 (48 SMAP, 23 MSL) |
| Trained model checkpoints | 284 |
| Detector configurations | 5 |
| Channel-level evaluations | 355 |
| Aligned test samples per method | 446,212 |
| Annotated anomalous samples in aligned test data | 51,525 |
| Evaluated annotated events | 91 |

## Methods

| Detector | Approach |
| --- | --- |
| LSTM V1 | Single-step telemetry forecasting and prediction-error scoring |
| LSTM V2 | Two-sided detection based on a rolling forecast-error statistic |
| Isolation Forest | Unsupervised detection using nine rolling temporal features |
| LSTM V3 | Multi-horizon forecasting with ten future target values |
| LSTM Autoencoder | Sequence reconstruction and target-feature reconstruction-error scoring |

The single-step forecasting checkpoint is shared by LSTM V1 and LSTM V2. Four models are trained per channel; five detector configurations are evaluated.

## Results

All metrics below come from the same temporally aligned test samples for each channel. ROC-AUC, average precision, F1, recall and false-positive rate (FPR) are macro averages across the 71 channels. Event recall pools the 91 evaluated annotated events across channels.

| Method | ROC-AUC ↑ | AP ↑ | F1 ↑ | Point recall ↑ | FPR ↓ | Events detected ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM V1 | 0.656 | 0.310 | 0.212 | 36.2% | 16.0% | 86/91 |
| LSTM V2 | 0.694 | **0.410** | 0.243 | **80.0%** | 55.7% | **89/91** |
| Isolation Forest | 0.653 | 0.298 | 0.162 | 42.9% | 25.6% | 56/91 |
| LSTM V3 | 0.681 | 0.358 | 0.221 | 37.6% | **14.1%** | 82/91 |
| LSTM Autoencoder | **0.697** | 0.403 | **0.290** | 56.2% | 22.4% | 72/91 |

![Global point-level metrics](assets/global_point_metrics.webp)

### Detection trade-offs

LSTM V2 detects 89 of 91 annotated events, but produces a high false-positive rate. LSTM V3 has the lowest macro false-positive rate among the compared configurations. The autoencoder achieves the highest macro F1 and ROC-AUC, although the ROC-AUC difference from LSTM V2 is small.

![Recall versus false-positive rate](assets/global_recall_fpr.webp)

### Differences between missions and channels

LSTM V2 gives the highest mean ROC-AUC on SMAP (0.730); the autoencoder gives the highest mean ROC-AUC on MSL (0.698). Isolation Forest achieves the highest ROC-AUC on 21 individual channels, despite its lower overall mean. No single detector dominates all channels.

![Performance by spacecraft](assets/global_spacecraft_auc.webp)

<details>
<summary>ROC-AUC distribution across channels</summary>

![Channel-level ROC-AUC distributions](assets/global_auc_distribution.webp)

</details>

## Evaluation protocol

1. Audit available channel files and anomaly annotations.
2. Split the original training series chronologically into training and validation subsets.
3. Fit preprocessing on the training subset and construct sliding windows of 100 observations.
4. Train four model types independently for each eligible channel; use validation-based threshold calibration.
5. Produce point-level anomaly scores and binary decisions for the five detector configurations.
6. Align all configurations on the common set of test indices for each channel.
7. Compute point-level and event-level metrics and verify their consistency against predictions and labels.
8. Aggregate results across channels and missions.

The local annotation file contained 82 rows but only 81 unique channel IDs. P-2 had duplicate annotations and T-10 had no annotation. These two channels were excluded, along with nine additional channels that had insufficient validation length for the chosen evaluation protocol. The resulting 71 channels are the scope of the reported benchmark.

## Dashboard

The Streamlit application reads saved benchmark outputs; it does not retrain models or connect to live spacecraft telemetry.

- **Overview:** mission filtering, model comparisons, recall–false-positive-rate trade-off, distributions, and a channel-level heatmap.
- **Channel explorer:** annotated events, telemetry (when the raw dataset is installed), anomaly scores, saved predictions, and confusion matrices.
- **Event analysis:** detected and missed events, coverage, delay, and pre-existing alerts.

## Getting started

### 1. Python environment

The experiments were run on Windows with Python 3.12 and PyTorch 2.7.1 + CUDA 12.8 using an NVIDIA GeForce RTX 3060 Laptop GPU. Isolation Forest runs on the CPU.

From the project directory (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch for your platform and hardware using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/). The original GPU environment used the CUDA 12.8 build of PyTorch 2.7.1.

Install the project's remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

### 2. Dataset

The source dataset and annotation file are distributed through the [Telemanom repository](https://github.com/khundman/telemanom). Follow its dataset acquisition instructions; do not assume the historical S3 download URL is still accessible.

Arrange the extracted training and test files as follows:

```text
data/raw/
├── train/
│   ├── P-1.npy
│   └── ...
├── test/
│   ├── P-1.npy
│   └── ...
└── labeled_anomalies.csv
```

The raw dataset is not included in this repository. For local dashboard use, it is optional: the benchmark tables and saved predictions provide the offline metrics and score timelines.

### 3. Reproduce the experiments

Audit the eligible channels and inspect the planned campaign:

```powershell
python scripts/audit_multichannel.py
python scripts/run_multichannel.py --dry-run
```

Run an individual channel through the full training and evaluation pipeline:

```powershell
python scripts/run_multichannel.py --channels M-1 --stop-on-error
```

Run the complete eligible-channel campaign:

```powershell
python scripts/run_multichannel.py --stop-on-error
python src/benchmark_global.py
```

The runner supports resuming previously completed steps. The global benchmark uses saved per-channel predictions and annotations, and rechecks their alignment and metrics.

### 4. Launch the interactive dashboard

Once the benchmark outputs have been generated or restored:

```powershell
python -m streamlit run app.py
```

The dashboard reads CSV files in `outputs/benchmark_global/`. The channel explorer additionally reads `outputs/benchmark/<channel>_benchmark_predictions.csv` and optionally `data/raw/test/<channel>.npy`. If only the global CSV files are available, the overview and event analysis can be used without the raw dataset or model checkpoints; individual prediction timelines require their corresponding prediction CSV.

## Repository layout

```text
Spacecraft-Anomaly-Detection/
├── app.py                         # Streamlit dashboard
├── assets/                        # Selected benchmark figures
├── scripts/
│   ├── audit_multichannel.py
│   ├── inspect_dataset.py
│   ├── run_multichannel.py
│   └── visualize_dataset.py
├── src/
│   ├── models/                    # LSTM networks
│   ├── preprocessing.py
│   ├── dataset*.py
│   ├── features.py
│   ├── train*.py
│   ├── evaluate*.py
│   ├── benchmark.py
│   └── benchmark_global.py
├── outputs/
│   ├── benchmark/                 # Channel predictions and evaluation tables
│   └── benchmark_global/          # Aggregated metrics and events
├── requirements.txt
└── README.md
```

Generated checkpoints, bulk training artifacts, raw telemetry, virtual environments, and transient caches are intentionally excluded from the source repository.

## Limitations

- This is an offline experimental benchmark, not a validated flight-ready anomaly detection system.
- The highest event recall does not establish reliable alerting. An event is counted as detected if at least one saved alert overlaps its evaluated interval; some alerts were already active before the event.
- Eight annotated events are only partially represented in the common evaluation interval.
- False-positive rates remain substantial, and some individual channels have ROC-AUC below 0.5.
- The benchmark uses one campaign on the selected channels. Architectural choices were explored during development, including on P-1; the reported comparisons should not be interpreted as independent, confirmatory model-selection results or proof of generalization to unseen spacecraft.

## Acknowledgments and reference

The telemetry and annotations originate from the Telemanom benchmark associated with:

K. Hundman, V. Constantinou, C. Laporte, I. Colwell and T. Soderstrom, *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018. [Telemanom source repository](https://github.com/khundman/telemanom).

This independent portfolio project uses the dataset for comparative experiments; it is not affiliated with or endorsed by NASA or JPL.
