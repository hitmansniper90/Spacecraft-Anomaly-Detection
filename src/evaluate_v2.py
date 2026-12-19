from pathlib import Path
import json
import ast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    confusion_matrix
)

from dataset import create_dataloaders
from models.lstm import LSTMPredictor
from evaluate import predict


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "models"
METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

CHANNEL = "P-1"
WINDOW = 100

LOW_QUANTILE = 0.005
HIGH_QUANTILE = 0.995


def rolling_mean(errors):

    return (
        pd.Series(errors)
        .rolling(
            window=WINDOW,
            min_periods=WINDOW
        )
        .mean()
        .to_numpy()
    )


def evaluate_v2():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint = torch.load(
        MODEL_DIR / f"{CHANNEL}_lstm_best.pth",
        map_location=device,
        weights_only=True
    )

    config = checkpoint["config"]

    loaders = create_dataloaders(
        channel=CHANNEL,
        window_size=config["window_size"],
        batch_size=config["batch_size"]
    )

    np.testing.assert_allclose(
        loaders["scaler"].mean_,
        checkpoint["scaler_mean"]
    )

    np.testing.assert_allclose(
        loaders["scaler"].scale_,
        checkpoint["scaler_scale"]
    )

    model = LSTMPredictor(
        input_size=checkpoint["input_size"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Validation-based calibration
    val = predict(
        model,
        loaders["val_loader"],
        device
    )

    val_mean = rolling_mean(val["errors"])

    val_mean = val_mean[
        np.isfinite(val_mean)
    ]

    low_threshold = float(
        np.quantile(val_mean, LOW_QUANTILE)
    )

    high_threshold = float(
        np.quantile(val_mean, HIGH_QUANTILE)
    )

    median = float(np.median(val_mean))

    lower_scale = max(
        median - low_threshold, 1e-8
    )

    upper_scale = max(
        high_threshold - median, 1e-8
    )

    print("=" * 60)
    print("LSTM V2 - TWO-SIDED ANOMALY DETECTION")
    print("=" * 60)

    print("Channel:", CHANNEL)
    print("Window:", WINDOW)
    print("Best epoch:", checkpoint["epoch"])

    print("\nTHRESHOLD CALIBRATION")
    print("Validation windows:", len(val_mean))
    print(f"Lower threshold: {low_threshold:.6f}")
    print(f"Upper threshold: {high_threshold:.6f}")
    print(f"Median: {median:.6f}")

    # Test predictions
    test = predict(
        model,
        loaders["test_loader"],
        device
    )

    test_mean = rolling_mean(test["errors"])

    valid = np.isfinite(test_mean)

    indices = test["indices"][valid]
    y_true = test["labels"][valid]

    values = test_mean[valid]

    # Normalize deviations from validation median
    lower_score = (
        median - values
    ) / lower_scale

    upper_score = (
        values - median
    ) / upper_scale

    anomaly_score = np.maximum(
        lower_score,
        upper_score
    )

    low_alerts = values < low_threshold
    high_alerts = values > high_threshold

    y_pred = (
        low_alerts | high_alerts
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "channel": CHANNEL,
        "model": "LSTM V2",
        "window": WINDOW,
        "lower_threshold": low_threshold,
        "upper_threshold": high_threshold,
        "evaluated_samples": int(len(y_true)),
        "ground_truth_anomalies": int(y_true.sum()),
        "predicted_anomalies": int(y_pred.sum()),
        "low_error_alerts": int(low_alerts.sum()),
        "high_error_alerts": int(high_alerts.sum()),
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
            roc_auc_score(y_true, anomaly_score)
        ),
        "average_precision": float(
            average_precision_score(
                y_true, anomaly_score
            )
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "false_positive_rate": float(
            fp / max(fp + tn, 1)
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
        e["detected"] for e in events
    )

    metrics["event_recall"] = (
        metrics["detected_events"] / len(events)
        if events else 0.0
    )

    print("\nTEST METRICS")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nEVENT DETECTION")

    for event in events:
        print(event)

    # Export results
    with open(
        METRICS_DIR / f"{CHANNEL}_lstm_v2_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    pd.DataFrame(events).to_csv(
        METRICS_DIR / f"{CHANNEL}_lstm_v2_events.csv",
        index=False
    )

    pd.DataFrame({
        "sample_index": indices,
        "rolling_error": values,
        "anomaly_score": anomaly_score,
        "ground_truth": y_true,
        "detected_anomaly": y_pred,
        "low_error_alert": low_alerts.astype(int),
        "high_error_alert": high_alerts.astype(int)
    }).to_csv(
        METRICS_DIR
        / f"{CHANNEL}_lstm_v2_predictions.csv",
        index=False
    )

    # Visualization
    fig, axes = plt.subplots(
        4, 1,
        figsize=(17, 12),
        sharex=True
    )

    fig.suptitle(
        f"LSTM V2 - Two-Sided Detection | {CHANNEL}",
        fontsize=16,
        fontweight="bold"
    )

    axes[0].plot(
        indices,
        values,
        linewidth=0.9,
        label="Rolling mean error"
    )

    axes[0].axhline(
        low_threshold,
        color="red",
        linestyle="--",
        label="Lower threshold"
    )

    axes[0].axhline(
        high_threshold,
        color="orange",
        linestyle="--",
        label="Upper threshold"
    )

    axes[0].set_title("Temporal Prediction Error")
    axes[0].legend()

    axes[1].plot(
        indices,
        anomaly_score,
        linewidth=0.9
    )

    axes[1].axhline(
        1,
        color="red",
        linestyle="--"
    )

    axes[1].set_title("Two-Sided Anomaly Score")

    axes[2].fill_between(
        indices, 0, y_true,
        step="mid",
        color="red",
        alpha=0.5
    )

    axes[2].set_title("NASA Ground Truth")

    axes[3].fill_between(
        indices, 0, y_pred,
        step="mid",
        color="orange",
        alpha=0.7
    )

    axes[3].set_title("Detected Anomalies")
    axes[3].set_xlabel("Sample index")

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
        / f"{CHANNEL}_lstm_v2_evaluation.png"
    )

    fig.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nFigure saved:", figure_path)
    print("Evaluation completed.")


if __name__ == "__main__":
    from cli import parse_channel
    CHANNEL = parse_channel('NASA evaluation - evaluate_v2.py')

    evaluate_v2()
