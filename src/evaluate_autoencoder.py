from pathlib import Path
import json
import ast
import time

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

from dataset_autoencoder import (
    create_autoencoder_dataloaders
)

from models.lstm_autoencoder import (
    LSTMAutoencoder
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "models"
METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = "P-1"
THRESHOLD_QUANTILE = 0.99
PRIMARY_SCORE = "target_mse"

SCORE_NAMES = [
    "global_mse",
    "target_mse",
    "last_step_error",
    "weighted_mse"
]


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize()


def compute_scores(
    model,
    loader,
    device,
    config
):

    model.eval()

    results = []
    offset = 0

    inference_time = 0.0

    with torch.inference_mode():

        for batch in loader:

            x = batch[0].to(
                device,
                non_blocking=True
            )

            synchronize(device)

            start_time = time.perf_counter()

            reconstruction = model(x)

            synchronize(device)

            inference_time += (
                time.perf_counter() - start_time
            )

            squared_error = (
                reconstruction - x
            ).square()

            global_mse = squared_error.mean(
                dim=(1, 2)
            )

            target_mse = squared_error[
                :, :, 0
            ].mean(dim=1)

            last_step_error = squared_error[
                :, -1, 0
            ]

            weighted_mse = (
                config["global_loss_weight"]
                * global_mse
                + config["target_loss_weight"]
                * target_mse
            )

            # Naive zero reconstruction baseline
            baseline_target_mse = (
                x[:, :, 0].square().mean(dim=1)
            )

            batch_size = x.size(0)

            if len(batch) == 4:

                indices = (
                    batch[3][:, -1].numpy()
                )

            else:

                starts = loader.dataset.starts[
                    offset:offset + batch_size
                ]

                indices = (
                    starts
                    + config["window_size"]
                    - 1
                )

            frame = pd.DataFrame({
                "sample_index": indices,

                "actual_value": (
                    x[:, -1, 0].cpu().numpy()
                ),

                "reconstructed_value": (
                    reconstruction[:, -1, 0]
                    .cpu().numpy()
                ),

                "global_mse": (
                    global_mse.cpu().numpy()
                ),

                "target_mse": (
                    target_mse.cpu().numpy()
                ),

                "last_step_error": (
                    last_step_error.cpu().numpy()
                ),

                "weighted_mse": (
                    weighted_mse.cpu().numpy()
                ),

                "baseline_target_mse": (
                    baseline_target_mse
                    .cpu().numpy()
                )
            })

            results.append(frame)

            offset += batch_size

    df = pd.concat(
        results,
        ignore_index=True
    )

    if not np.isfinite(
        df.select_dtypes(include=[np.number])
        .to_numpy()
    ).all():

        raise RuntimeError(
            "Non-finite reconstruction scores."
        )

    return df, inference_time


def calculate_metrics(
    y_true,
    scores,
    threshold
):

    y_pred = (
        scores > threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),

        "evaluated_samples": len(y_true),

        "ground_truth_anomalies": int(
            y_true.sum()
        ),

        "predicted_anomalies": int(
            y_pred.sum()
        ),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                scores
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


def evaluate_events(
    indices,
    y_pred,
    intervals
):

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
            "start": int(start),
            "end": int(end),

            "detected": bool(
                len(detected)
            ),

            "delay_samples": (
                int(detected[0] - start)
                if len(detected)
                else None
            ),

            "event_coverage": float(
                y_pred[mask].mean()
            )
        })

    return events


def evaluate():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint = torch.load(
        MODEL_DIR
        / f"{CHANNEL}_lstm_autoencoder_best.pth",
        map_location=device,
        weights_only=True
    )

    config = checkpoint["config"]

    result = create_autoencoder_dataloaders(
        channel=CHANNEL,
        window_size=config["window_size"],
        batch_size=config["batch_size"]
    )

    data = result["data"]

    # Verify scaler consistency
    np.testing.assert_allclose(
        data["scaler"].mean_,
        checkpoint["scaler_mean"]
    )

    np.testing.assert_allclose(
        data["scaler"].scale_,
        checkpoint["scaler_scale"]
    )

    model = LSTMAutoencoder(
        input_size=checkpoint["input_size"],
        hidden_size=config["hidden_size"],
        latent_size=config["latent_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("=" * 60)
    print("LSTM AUTOENCODER EVALUATION")
    print("=" * 60)

    print("Channel:", CHANNEL)
    print("Device:", device)
    print("Best epoch:", checkpoint["epoch"])
    print("Primary score:", PRIMARY_SCORE)

    # Validation scores
    val_df, _ = compute_scores(
        model,
        result["val_loader"],
        device,
        config
    )

    thresholds = {}

    print("\nTHRESHOLD CALIBRATION")

    for name in SCORE_NAMES:

        threshold = float(
            np.quantile(
                val_df[name],
                THRESHOLD_QUANTILE
            )
        )

        thresholds[name] = threshold

        alert_rate = (
            val_df[name] > threshold
        ).mean()

        print(
            f"{name}: "
            f"threshold={threshold:.6f} "
            f"| alert rate={alert_rate:.2%}"
        )

    # Compare reconstruction against zero baseline
    print("\nRECONSTRUCTION BASELINE")

    model_mse = float(
        val_df["target_mse"].mean()
    )

    baseline_mse = float(
        val_df["baseline_target_mse"].mean()
    )

    improvement = (
        1 - model_mse / max(baseline_mse, 1e-12)
    )

    print(
        f"Autoencoder target MSE: "
        f"{model_mse:.6f}"
    )

    print(
        f"Zero baseline target MSE: "
        f"{baseline_mse:.6f}"
    )

    print(
        f"Relative improvement: "
        f"{improvement:.2%}"
    )

    # Test scores
    test_df, inference_time = compute_scores(
        model,
        result["test_loader"],
        device,
        config
    )

    indices = test_df[
        "sample_index"
    ].to_numpy(dtype=int)

    y_true = data["test_labels"][indices]

    test_df["ground_truth"] = y_true

    # Compare all scores
    score_analysis = []

    for name in SCORE_NAMES:

        scores = test_df[name].to_numpy()

        score_metrics = calculate_metrics(
            y_true,
            scores,
            thresholds[name]
        )

        score_analysis.append({
            "score": name,
            **score_metrics
        })

        test_df[f"detected_{name}"] = (
            scores > thresholds[name]
        ).astype(int)

    analysis_df = pd.DataFrame(
        score_analysis
    )

    # Primary detection method
    scores = test_df[
        PRIMARY_SCORE
    ].to_numpy()

    threshold = thresholds[PRIMARY_SCORE]

    y_pred = (
        scores > threshold
    ).astype(int)

    test_df["anomaly_score"] = scores
    test_df["detected_anomaly"] = y_pred

    metrics = {
        "channel": CHANNEL,
        "model": "LSTM Autoencoder",
        "primary_score": PRIMARY_SCORE,
        "window_size": config["window_size"],
        "latent_size": config["latent_size"],
        "best_epoch": checkpoint["epoch"],

        **calculate_metrics(
            y_true,
            scores,
            threshold
        ),

        "validation_target_mse": model_mse,

        "validation_zero_baseline_mse": (
            baseline_mse
        ),

        "reconstruction_improvement": (
            improvement
        ),

        "inference_time_seconds": (
            inference_time
        ),

        "mean_batch_inference_ms_per_window": (
            inference_time
            / len(test_df)
            * 1000
        ),

        "inference_windows_per_second": (
            len(test_df)
            / max(inference_time, 1e-12)
        )
    }

    # NASA event annotations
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

    events = evaluate_events(
        indices,
        y_pred,
        intervals
    )

    metrics["total_events"] = len(events)

    metrics["detected_events"] = sum(
        event["detected"]
        for event in events
    )

    metrics["event_recall"] = (
        metrics["detected_events"] / len(events)
        if events else 0.0
    )

    # Terminal report
    print("\nTEST METRICS")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nSCORE COMPARISON")

    print(
        analysis_df[[
            "score",
            "roc_auc",
            "average_precision",
            "precision",
            "recall",
            "f1",
            "false_positive_rate"
        ]]
        .round(6)
        .to_string(index=False)
    )

    print("\nEVENT DETECTION")

    for event in events:
        print(event)

    # Export results
    prefix = f"{CHANNEL}_lstm_autoencoder"

    with open(
        METRICS_DIR / f"{prefix}_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    with open(
        METRICS_DIR / f"{prefix}_thresholds.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(thresholds, file, indent=4)

    test_df.to_csv(
        METRICS_DIR / f"{prefix}_predictions.csv",
        index=False
    )

    val_df.to_csv(
        METRICS_DIR / f"{prefix}_validation.csv",
        index=False
    )

    analysis_df.to_csv(
        METRICS_DIR / f"{prefix}_score_analysis.csv",
        index=False
    )

    pd.DataFrame(events).to_csv(
        METRICS_DIR / f"{prefix}_events.csv",
        index=False
    )

    # Evaluation visualization
    fig, axes = plt.subplots(
        5,
        1,
        figsize=(17, 15),
        sharex=True
    )

    fig.suptitle(
        f"LSTM Autoencoder Evaluation | {CHANNEL}",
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
        test_df["reconstructed_value"],
        linewidth=0.8,
        label="Reconstructed telemetry"
    )

    axes[0].set_title(
        "Telemetry Reconstruction"
    )

    axes[0].legend()

    axes[1].plot(
        indices,
        test_df["global_mse"],
        linewidth=0.8,
        label="Global MSE"
    )

    axes[1].plot(
        indices,
        test_df["target_mse"],
        linewidth=0.8,
        label="Target MSE"
    )

    axes[1].set_title(
        "Reconstruction Errors"
    )

    axes[1].legend()

    axes[2].plot(
        indices,
        scores,
        linewidth=0.9,
        label=PRIMARY_SCORE
    )

    axes[2].axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Validation threshold"
    )

    axes[2].set_title(
        "Primary Anomaly Score"
    )

    axes[2].legend()

    axes[3].fill_between(
        indices,
        0,
        y_true,
        step="mid",
        color="red",
        alpha=0.5
    )

    axes[3].set_title(
        "NASA Ground Truth"
    )

    axes[4].fill_between(
        indices,
        0,
        y_pred,
        step="mid",
        color="orange",
        alpha=0.7
    )

    axes[4].set_title(
        "Detected Anomalies"
    )

    axes[4].set_xlabel(
        "Sample index"
    )

    for ax in axes:

        ax.grid(alpha=0.25)

        for start, end in intervals:

            ax.axvspan(
                start,
                end,
                color="red",
                alpha=0.08
            )

    fig.tight_layout()

    figure_path = (
        FIGURES_DIR
        / f"{prefix}_evaluation.png"
    )

    fig.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Reconstruction score distributions
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10)
    )

    for ax, name in zip(
        axes.ravel(),
        SCORE_NAMES
    ):

        values = test_df[name].to_numpy()

        bins = np.histogram_bin_edges(
            values,
            bins=60
        )

        ax.hist(
            values[y_true == 0],
            bins=bins,
            density=True,
            alpha=0.6,
            label="Normal samples"
        )

        ax.hist(
            values[y_true == 1],
            bins=bins,
            density=True,
            alpha=0.6,
            label="Anomalous samples"
        )

        ax.axvline(
            thresholds[name],
            color="red",
            linestyle="--",
            label="Threshold"
        )

        ax.set_title(name)
        ax.set_xlabel("Reconstruction error")
        ax.set_ylabel("Probability density")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"Reconstruction Error Distribution | {CHANNEL}"
    )

    fig.tight_layout()

    distribution_path = (
        FIGURES_DIR
        / f"{prefix}_error_distribution.png"
    )

    fig.savefig(
        distribution_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print("Evaluation figure:", figure_path)

    print(
        "Distribution figure:",
        distribution_path
    )


if __name__ == "__main__":
    from cli import parse_channel
    CHANNEL = parse_channel('NASA evaluation - evaluate_autoencoder.py')

    evaluate()
