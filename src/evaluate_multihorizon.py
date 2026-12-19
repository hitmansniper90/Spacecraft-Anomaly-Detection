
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
    confusion_matrix
)

from dataset_multihorizon import (
    create_multihorizon_dataloaders
)

from models.lstm_multihorizon import (
    LSTMMultiHorizon
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "models"
METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = "P-1"
THRESHOLD_QUANTILE = 0.99


def predict(model, loader, device, window_size):

    model.eval()

    predictions = []
    targets = []
    indices = []

    offset = 0

    with torch.inference_mode():

        for batch in loader:

            x = batch[0].to(
                device,
                non_blocking=True
            )

            y = batch[1]

            pred = model(x).cpu().numpy()

            predictions.append(pred)
            targets.append(y.numpy())

            if len(batch) == 4:

                batch_indices = batch[3].numpy()

            else:

                starts = (
                    loader.dataset.starts[
                        offset:offset + len(y)
                    ]
                )

                batch_indices = (
                    starts[:, None]
                    + window_size
                    + np.arange(y.shape[1])[None, :]
                )

            indices.append(batch_indices)

            offset += len(y)

    return {
        "predictions": np.concatenate(predictions),
        "targets": np.concatenate(targets),
        "indices": np.concatenate(indices)
    }


def aggregate_predictions(result, signal_length):

    pred = result["predictions"].astype(np.float64)
    true = result["targets"].astype(np.float64)
    idx = result["indices"]

    errors = np.abs(pred - true)

    counts = np.zeros(signal_length, dtype=np.int64)

    error_sum = np.zeros(signal_length)
    error_max = np.zeros(signal_length)

    prediction_sum = np.zeros(signal_length)
    prediction_squared_sum = np.zeros(signal_length)

    flat_idx = idx.ravel()
    flat_pred = pred.ravel()
    flat_errors = errors.ravel()

    np.add.at(counts, flat_idx, 1)

    np.add.at(
        error_sum,
        flat_idx,
        flat_errors
    )

    np.maximum.at(
        error_max,
        flat_idx,
        flat_errors
    )

    np.add.at(
        prediction_sum,
        flat_idx,
        flat_pred
    )

    np.add.at(
        prediction_squared_sum,
        flat_idx,
        flat_pred ** 2
    )

    # Keep only samples with all horizon predictions
    horizon = pred.shape[1]

    valid = counts == horizon

    valid_indices = np.flatnonzero(valid)

    mean_error = (
        error_sum[valid] / counts[valid]
    )

    mean_prediction = (
        prediction_sum[valid] / counts[valid]
    )

    prediction_variance = (
        prediction_squared_sum[valid]
        / counts[valid]
        - mean_prediction ** 2
    )

    disagreement = np.sqrt(
        np.maximum(prediction_variance, 0)
    )

    return pd.DataFrame({
        "sample_index": valid_indices,
        "prediction_count": counts[valid],
        "mean_prediction": mean_prediction,
        "mean_error": mean_error,
        "max_error": error_max[valid],
        "prediction_disagreement": disagreement
    })


def evaluate():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint = torch.load(
        MODEL_DIR
        / f"{CHANNEL}_lstm_multihorizon_best.pth",
        map_location=device,
        weights_only=True
    )

    config = checkpoint["config"]

    result = create_multihorizon_dataloaders(
        channel=CHANNEL,
        window_size=config["window_size"],
        horizon=config["horizon"],
        batch_size=config["batch_size"]
    )

    data = result["data"]

    # Verify preprocessing consistency
    np.testing.assert_allclose(
        data["scaler"].mean_,
        checkpoint["scaler_mean"]
    )

    np.testing.assert_allclose(
        data["scaler"].scale_,
        checkpoint["scaler_scale"]
    )

    model = LSTMMultiHorizon(
        input_size=checkpoint["input_size"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        horizon=config["horizon"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("=" * 60)
    print("LSTM MULTI-HORIZON EVALUATION")
    print("=" * 60)

    print("Channel:", CHANNEL)
    print("Device:", device)
    print("Best epoch:", checkpoint["epoch"])
    print("Horizon:", config["horizon"])

    # Validation predictions
    val_result = predict(
        model,
        result["val_loader"],
        device,
        config["window_size"]
    )

    val_df = aggregate_predictions(
        val_result,
        len(data["val"])
    )

    threshold = float(
        np.quantile(
            val_df["mean_error"],
            THRESHOLD_QUANTILE
        )
    )

    validation_alert_rate = float(
        (val_df["mean_error"] > threshold).mean()
    )

    print("\nTHRESHOLD CALIBRATION")
    print("Validation samples:", len(val_df))
    print("Quantile:", THRESHOLD_QUANTILE)
    print(f"Threshold: {threshold:.6f}")
    print(
        "Validation alert rate:",
        f"{validation_alert_rate:.2%}"
    )

    # Test predictions
    test_result = predict(
        model,
        result["test_loader"],
        device,
        config["window_size"]
    )

    test_df = aggregate_predictions(
        test_result,
        len(data["test"])
    )

    indices = test_df[
        "sample_index"
    ].to_numpy(dtype=int)

    y_true = data["test_labels"][indices]

    scores = test_df["mean_error"].to_numpy()

    y_pred = (
        scores > threshold
    ).astype(int)

    test_df["actual_value"] = (
        data["test"][indices, 0]
    )

    test_df["ground_truth"] = y_true
    test_df["detected_anomaly"] = y_pred
    test_df["anomaly_score"] = scores

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "channel": CHANNEL,
        "model": "LSTM V3 Multi-Horizon",
        "window_size": config["window_size"],
        "horizon": config["horizon"],
        "best_epoch": checkpoint["epoch"],
        "threshold": threshold,
        "evaluated_samples": len(y_true),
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
            roc_auc_score(y_true, scores)
        ),

        "average_precision": float(
            average_precision_score(y_true, scores)
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        "false_positive_rate": float(
            fp / max(fp + tn, 1)
        )
    }

    # Compare alternative scores
    score_analysis = []

    for name in [
        "mean_error",
        "max_error",
        "prediction_disagreement"
    ]:

        score = test_df[name].to_numpy()

        score_analysis.append({
            "score": name,
            "roc_auc": float(
                roc_auc_score(y_true, score)
            ),
            "average_precision": float(
                average_precision_score(
                    y_true, score
                )
            )
        })

    # Prediction quality by horizon
    horizon_errors = (
        test_result["predictions"]
        - test_result["targets"]
    )

    horizon_df = pd.DataFrame({
        "horizon": np.arange(
            1,
            config["horizon"] + 1
        ),
        "mae": np.abs(
            horizon_errors
        ).mean(axis=0),
        "rmse": np.sqrt(
            (horizon_errors ** 2).mean(axis=0)
        )
    })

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
                if len(detected)
                else None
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

    print("\nTEST METRICS")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nALTERNATIVE ANOMALY SCORES")

    print(
        pd.DataFrame(score_analysis)
        .round(6)
        .to_string(index=False)
    )

    print("\nPREDICTION ERROR BY HORIZON")

    print(
        horizon_df.round(6)
        .to_string(index=False)
    )

    print("\nEVENT DETECTION")

    for event in events:
        print(event)

    # Export results
    prefix = f"{CHANNEL}_lstm_multihorizon"

    with open(
        METRICS_DIR / f"{prefix}_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    test_df.to_csv(
        METRICS_DIR / f"{prefix}_predictions.csv",
        index=False
    )

    pd.DataFrame(events).to_csv(
        METRICS_DIR / f"{prefix}_events.csv",
        index=False
    )

    pd.DataFrame(score_analysis).to_csv(
        METRICS_DIR / f"{prefix}_score_analysis.csv",
        index=False
    )

    horizon_df.to_csv(
        METRICS_DIR / f"{prefix}_horizon_errors.csv",
        index=False
    )

    # Evaluation visualization
    fig, axes = plt.subplots(
        5, 1,
        figsize=(17, 15),
        sharex=True
    )

    fig.suptitle(
        f"LSTM Multi-Horizon Evaluation | {CHANNEL}",
        fontsize=16,
        fontweight="bold"
    )

    axes[0].plot(
        indices,
        test_df["actual_value"],
        linewidth=0.8,
        label="Actual telemetry"
    )

    axes[0].plot(
        indices,
        test_df["mean_prediction"],
        linewidth=0.8,
        alpha=0.8,
        label="Mean prediction"
    )

    axes[0].set_title("Telemetry Prediction")
    axes[0].legend()

    axes[1].plot(
        indices,
        test_df["mean_error"],
        linewidth=0.9,
        label="Mean error"
    )

    axes[1].plot(
        indices,
        test_df["max_error"],
        linewidth=0.7,
        alpha=0.5,
        label="Max error"
    )

    axes[1].axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Mean error threshold"
    )

    axes[1].set_title("Multi-Horizon Prediction Errors")
    axes[1].legend()

    axes[2].plot(
        indices,
        test_df["prediction_disagreement"],
        linewidth=0.9
    )

    axes[2].set_title("Prediction Disagreement")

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
        FIGURES_DIR / f"{prefix}_evaluation.png"
    )

    fig.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Horizon error visualization
    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.plot(
        horizon_df["horizon"],
        horizon_df["mae"],
        marker="o",
        label="MAE"
    )

    ax.plot(
        horizon_df["horizon"],
        horizon_df["rmse"],
        marker="s",
        label="RMSE"
    )

    ax.set_title("Prediction Error by Horizon")
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Normalized prediction error")
    ax.set_xticks(horizon_df["horizon"])
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{prefix}_horizon_errors.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print("Figure saved:", figure_path)


if __name__ == "__main__":
    from cli import parse_channel
    CHANNEL = parse_channel('NASA evaluation - evaluate_multihorizon.py')

    evaluate()
