from pathlib import Path
import json
import ast
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from preprocessing import load_channel
from features import extract_features, FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "models"
METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

CHANNEL = "P-1"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def evaluate():

    print("=" * 60)
    print("NASA SPACECRAFT - ISOLATION FOREST EVALUATION")
    print("=" * 60)

    # Load locally trained model
    checkpoint = joblib.load(
        MODEL_DIR / f"{CHANNEL}_isolation_forest.joblib"
    )

    model = checkpoint["model"]
    config = checkpoint["config"]
    threshold = checkpoint["threshold"]

    data = load_channel(CHANNEL)

    # Verify preprocessing consistency
    np.testing.assert_allclose(
        data["scaler"].mean_,
        checkpoint["scaler_mean"]
    )

    np.testing.assert_allclose(
        data["scaler"].scale_,
        checkpoint["scaler_scale"]
    )

    assert checkpoint["feature_names"] == FEATURE_NAMES

    # Feature extraction
    start_features = time.perf_counter()

    features, indices = extract_features(
        data["test"],
        window_size=config["window_size"]
    )

    feature_time = (
        time.perf_counter() - start_features
    )

    y_true = data["test_labels"][indices]

    print("Channel:", CHANNEL)
    print("Spacecraft:", data["spacecraft"])
    print("Device: CPU")
    print("Test features:", features.shape)
    print(f"Threshold: {threshold:.6f}")

    # Inference
    start_inference = time.perf_counter()

    anomaly_scores = -model.score_samples(
        features
    )

    inference_time = (
        time.perf_counter() - start_inference
    )

    y_pred = (
        anomaly_scores > threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "channel": CHANNEL,
        "model": "Isolation Forest",
        "window": config["window_size"],
        "threshold": float(threshold),
        "evaluated_samples": int(len(y_true)),
        "ground_truth_anomalies": int(y_true.sum()),
        "predicted_anomalies": int(y_pred.sum()),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true, anomaly_scores
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_true, anomaly_scores
            )
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        "false_positive_rate": float(
            fp / max(fp + tn, 1)
        ),

        "feature_extraction_seconds": feature_time,
        "inference_seconds": inference_time,

        "inference_ms_per_sample": (
            inference_time / len(features) * 1000
        ),

        "inference_samples_per_second": (
            len(features) / max(inference_time, 1e-12)
        )
    }

    # Event-level evaluation
    annotations = pd.read_csv(
        ROOT / "data" / "raw"
        / "labeled_anomalies.csv"
    )

    row = annotations.loc[
        annotations["chan_id"] == CHANNEL
    ].iloc[0]

    intervals = ast.literal_eval(
        row["anomaly_sequences"]
    )

    events = []

    for start, end in sorted(intervals):

        mask = (
            (indices >= start)
            & (indices <= end)
        )

        if not mask.any():
            continue

        detected = indices[
            mask & (y_pred == 1)
        ]

        events.append({
            "start": start,
            "end": end,
            "detected": bool(len(detected)),

            "delay_samples": (
                int(detected[0] - start)
                if len(detected) else None
            ),

            "event_coverage": float(
                y_pred[mask].mean()
            )
        })

    metrics["total_events"] = len(events)

    metrics["detected_events"] = sum(
        event["detected"]
        for event in events
    )

    metrics["event_recall"] = (
        metrics["detected_events"] / len(events)
        if events else 0.0
    )

    # Print metrics
    print("\nTEST METRICS")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nEVENT DETECTION")

    for event in events:
        print(event)

    # Export metrics
    metrics_path = (
        METRICS_DIR
        / f"{CHANNEL}_isolation_forest_metrics.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame(events).to_csv(
        METRICS_DIR
        / f"{CHANNEL}_isolation_forest_events.csv",
        index=False
    )

    # Export predictions
    predictions = pd.DataFrame(
        features,
        columns=FEATURE_NAMES
    )

    predictions.insert(
        0, "sample_index", indices
    )

    predictions["anomaly_score"] = anomaly_scores
    predictions["ground_truth"] = y_true
    predictions["detected_anomaly"] = y_pred

    predictions.to_csv(
        METRICS_DIR
        / f"{CHANNEL}_isolation_forest_predictions.csv",
        index=False
    )

    # Restore original telemetry scale
    telemetry = (
        data["test"][:, 0]
        * data["scaler"].scale_[0]
        + data["scaler"].mean_[0]
    )

    # Visualization
    fig, axes = plt.subplots(
        5, 1,
        figsize=(17, 15),
        sharex=True
    )

    fig.suptitle(
        f"NASA Isolation Forest Evaluation | {CHANNEL}",
        fontsize=16,
        fontweight="bold"
    )

    axes[0].plot(
        indices,
        telemetry[indices],
        linewidth=0.8
    )

    axes[0].set_title("Original Telemetry")
    axes[0].set_ylabel("Telemetry")

    axes[1].plot(
        indices,
        predictions["std"],
        linewidth=0.9,
        label="Rolling standard deviation"
    )

    axes[1].plot(
        indices,
        predictions["mean_abs_diff"],
        linewidth=0.9,
        label="Mean absolute difference"
    )

    axes[1].set_title("Temporal Features")
    axes[1].legend()

    axes[2].plot(
        indices,
        anomaly_scores,
        linewidth=0.9,
        label="Isolation Forest score"
    )

    axes[2].axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Detection threshold"
    )

    axes[2].set_title("Anomaly Score")
    axes[2].legend()

    axes[3].fill_between(
        indices,
        0,
        y_true,
        step="mid",
        color="red",
        alpha=0.5
    )

    axes[3].set_title("NASA Ground Truth")

    axes[4].fill_between(
        indices,
        0,
        y_pred,
        step="mid",
        color="orange",
        alpha=0.7
    )

    axes[4].set_title("Detected Anomalies")
    axes[4].set_xlabel("Sample index")

    for ax in axes:

        ax.grid(alpha=0.25)

        for start, end in intervals:

            ax.axvspan(
                start,
                end,
                color="red",
                alpha=0.08
            )

    plt.tight_layout()

    figure_path = (
        FIGURES_DIR
        / f"{CHANNEL}_isolation_forest_evaluation.png"
    )

    fig.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print("Metrics saved:", metrics_path)
    print("Figure saved:", figure_path)


if __name__ == "__main__":
    from cli import parse_channel
    CHANNEL = parse_channel('NASA evaluation - evaluate_isolation_forest.py')

    evaluate()
