from pathlib import Path
import json
import ast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error
)

from dataset import create_dataloaders
from models.lstm import LSTMPredictor


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "models"
METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = "P-1"
QUANTILE = 0.99


@torch.inference_mode()
def predict(model, loader, device):

    predictions = []
    targets = []
    labels = []
    indices = []

    model.eval()

    for batch in loader:

        x, y = batch[:2]

        x = x.to(device, non_blocking=True)

        prediction = model(x)

        predictions.append(
            prediction.cpu().numpy().reshape(-1)
        )

        targets.append(
            y.numpy().reshape(-1)
        )

        if len(batch) == 4:

            labels.append(batch[2].numpy())
            indices.append(batch[3].numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    result = {
        "predictions": predictions,
        "targets": targets,
        "errors": np.abs(targets - predictions)
    }

    if labels:

        result["labels"] = np.concatenate(labels)
        result["indices"] = np.concatenate(indices)

    return result


def evaluate():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model_path = (
        MODEL_DIR / f"{CHANNEL}_lstm_best.pth"
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    config = checkpoint["config"]

    loaders = create_dataloaders(
        channel=CHANNEL,
        window_size=config["window_size"],
        batch_size=config["batch_size"]
    )

    scaler = loaders["scaler"]

    # Verify preprocessing consistency
    np.testing.assert_allclose(
        scaler.mean_,
        checkpoint["scaler_mean"]
    )

    np.testing.assert_allclose(
        scaler.scale_,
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

    print("=" * 60)
    print("NASA SPACECRAFT - ANOMALY EVALUATION")
    print("=" * 60)

    print("Channel:", CHANNEL)
    print("Device:", device)
    print("Best epoch:", checkpoint["epoch"])

    # Threshold calibration: validation only
    val = predict(
        model,
        loaders["val_loader"],
        device
    )

    threshold = float(
        np.quantile(val["errors"], QUANTILE)
    )

    print("\nTHRESHOLD CALIBRATION")
    print("Quantile:", QUANTILE)
    print(f"Threshold: {threshold:.6f}")
    print(
        "Validation false alarm rate:",
        f"{100 * np.mean(val['errors'] > threshold):.2f}%"
    )

    # Final test evaluation
    test = predict(
        model,
        loaders["test_loader"],
        device
    )

    y_true = test["labels"]
    errors = test["errors"]
    indices = test["indices"]

    y_pred = (errors > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "channel": CHANNEL,
        "best_epoch": checkpoint["epoch"],
        "threshold_quantile": QUANTILE,
        "threshold": threshold,
        "evaluated_samples": int(len(y_true)),
        "ground_truth_anomalies": int(y_true.sum()),
        "predicted_anomalies": int(y_pred.sum()),
        "mae": float(
            mean_absolute_error(
                test["targets"],
                test["predictions"]
            )
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(
                test["targets"],
                test["predictions"]
            ))
        ),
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
            roc_auc_score(y_true, errors)
        ),
        "average_precision": float(
            average_precision_score(y_true, errors)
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

        detected_indices = indices[
            mask & (y_pred == 1)
        ]

        detected = len(detected_indices) > 0

        delay = (
            int(detected_indices[0] - start)
            if detected else None
        )

        events.append({
            "start": start,
            "end": end,
            "detected": bool(detected),
            "detection_delay_samples": delay,
            "detected_points": int(
                len(detected_indices)
            ),
            "event_recall": float(
                y_pred[mask].mean()
            )
        })

    detected_events = sum(
        event["detected"] for event in events
    )

    metrics["total_events"] = len(events)
    metrics["detected_events"] = detected_events
    metrics["event_recall"] = (
        detected_events / len(events)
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

    # Export numerical results
    metrics_path = (
        METRICS_DIR / f"{CHANNEL}_lstm_metrics.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame(events).to_csv(
        METRICS_DIR / f"{CHANNEL}_lstm_events.csv",
        index=False
    )

    # Restore original dataset scale
    actual = (
        test["targets"] * scaler.scale_[0]
        + scaler.mean_[0]
    )

    predicted = (
        test["predictions"] * scaler.scale_[0]
        + scaler.mean_[0]
    )

    pd.DataFrame({
        "sample_index": indices,
        "actual": actual,
        "predicted": predicted,
        "anomaly_score": errors,
        "ground_truth": y_true,
        "detected_anomaly": y_pred
    }).to_csv(
        METRICS_DIR / f"{CHANNEL}_lstm_predictions.csv",
        index=False
    )

    # Visualization
    fig, axes = plt.subplots(
        4, 1,
        figsize=(17, 13),
        sharex=True
    )

    fig.suptitle(
        f"NASA Spacecraft Anomaly Detection | {CHANNEL}",
        fontsize=16,
        fontweight="bold"
    )

    axes[0].plot(
        indices, actual,
        label="Actual telemetry",
        linewidth=0.8
    )

    axes[0].plot(
        indices, predicted,
        label="LSTM prediction",
        linewidth=0.8,
        alpha=0.8
    )

    axes[0].set_title("Actual vs Predicted Telemetry")
    axes[0].set_ylabel("Telemetry")
    axes[0].legend()

    axes[1].plot(
        indices, errors,
        linewidth=0.8,
        label="Prediction error"
    )

    axes[1].axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Detection threshold"
    )

    axes[1].set_title("Anomaly Score")
    axes[1].set_ylabel("Absolute error")
    axes[1].legend()

    axes[2].fill_between(
        indices,
        0,
        y_true,
        step="mid",
        color="red",
        alpha=0.5
    )

    axes[2].set_title("NASA Ground Truth")
    axes[2].set_ylabel("Anomaly")

    axes[3].fill_between(
        indices,
        0,
        y_pred,
        step="mid",
        color="orange",
        alpha=0.7
    )

    axes[3].set_title("Detected Anomalies")
    axes[3].set_ylabel("Detection")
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
        FIGURES_DIR / f"{CHANNEL}_lstm_evaluation.png"
    )

    fig.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nMetrics saved:", metrics_path)
    print("Figure saved:", figure_path)
    print("\nEvaluation completed.")


if __name__ == "__main__":
    from cli import parse_channel
    CHANNEL = parse_channel('NASA evaluation - evaluate.py')

    evaluate()
