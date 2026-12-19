from pathlib import Path
import time
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest

from preprocessing import load_channel
from features import extract_features, FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "models"
METRICS_DIR = ROOT / "outputs" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


CONFIG = {
    "channel": "P-1",
    "window_size": 100,
    "n_estimators": 200,
    "max_samples": 256,
    "contamination": "auto",
    "threshold_quantile": 0.99,
    "random_state": 42,
    "n_jobs": -1
}


def train():

    channel = CONFIG["channel"]

    data = load_channel(channel)

    train_features, _ = extract_features(
        data["train"],
        window_size=CONFIG["window_size"]
    )

    val_features, val_indices = extract_features(
        data["val"],
        window_size=CONFIG["window_size"]
    )

    print("=" * 60)
    print("NASA SPACECRAFT - ISOLATION FOREST")
    print("=" * 60)

    print("Channel:", channel)
    print("Spacecraft:", data["spacecraft"])
    print("Device: CPU")
    print("Configuration:", CONFIG)

    print("\nDATASET")
    print("Train shape:", train_features.shape)
    print("Validation shape:", val_features.shape)
    print("Features:", FEATURE_NAMES)

    model = IsolationForest(
        n_estimators=CONFIG["n_estimators"],
        max_samples=CONFIG["max_samples"],
        contamination=CONFIG["contamination"],
        random_state=CONFIG["random_state"],
        n_jobs=CONFIG["n_jobs"]
    )

    print("\nTRAINING")

    start_time = time.perf_counter()

    model.fit(train_features)

    training_time = (
        time.perf_counter() - start_time
    )

    # Higher score means more anomalous
    train_scores = -model.score_samples(
        train_features
    )

    val_scores = -model.score_samples(
        val_features
    )

    # Calibrate using validation data only
    threshold = float(
        np.quantile(
            val_scores,
            CONFIG["threshold_quantile"]
        )
    )

    val_alerts = val_scores > threshold

    validation_alert_rate = float(
        val_alerts.mean()
    )

    print(f"Training time: {training_time:.4f}s")
    print("Trees:", len(model.estimators_))

    print("\nTRAIN SCORE STATISTICS")
    print(f"Mean: {train_scores.mean():.6f}")
    print(f"Std: {train_scores.std():.6f}")
    print(f"Min: {train_scores.min():.6f}")
    print(f"Max: {train_scores.max():.6f}")

    print("\nVALIDATION SCORE STATISTICS")
    print(f"Mean: {val_scores.mean():.6f}")
    print(f"Std: {val_scores.std():.6f}")
    print(f"Min: {val_scores.min():.6f}")
    print(f"Max: {val_scores.max():.6f}")

    print("\nTHRESHOLD CALIBRATION")
    print(
        "Quantile:",
        CONFIG["threshold_quantile"]
    )

    print(f"Threshold: {threshold:.6f}")

    print(
        "Validation alert rate:",
        f"{validation_alert_rate * 100:.2f}%"
    )

    # Save model and preprocessing metadata
    model_path = (
        MODEL_DIR
        / f"{channel}_isolation_forest.joblib"
    )

    checkpoint = {
        "model": model,
        "config": CONFIG,
        "threshold": threshold,
        "feature_names": FEATURE_NAMES,
        "scaler_mean": data["scaler"].mean_.tolist(),
        "scaler_scale": data["scaler"].scale_.tolist()
    }

    joblib.dump(
        checkpoint,
        model_path,
        compress=3
    )

    metrics = {
        "channel": channel,
        "model": "Isolation Forest",
        "training_time_seconds": training_time,
        "n_estimators": len(model.estimators_),
        "n_features": len(FEATURE_NAMES),
        "train_samples": len(train_features),
        "validation_samples": len(val_features),
        "threshold": threshold,
        "validation_alert_rate": validation_alert_rate,
        "train_score_mean": float(
            train_scores.mean()
        ),
        "train_score_std": float(
            train_scores.std()
        ),
        "val_score_mean": float(
            val_scores.mean()
        ),
        "val_score_std": float(
            val_scores.std()
        ),
        "config": CONFIG
    }

    metrics_path = (
        METRICS_DIR
        / f"{channel}_isolation_forest_training.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame({
        "sample_index": val_indices,
        "anomaly_score": val_scores,
        "detected_anomaly": val_alerts.astype(int)
    }).to_csv(
        METRICS_DIR
        / f"{channel}_isolation_forest_validation.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Model saved:", model_path)
    print("Metrics saved:", metrics_path)

    print(
        "Model size:",
        f"{model_path.stat().st_size / 1024:.2f} KB"
    )


if __name__ == "__main__":
    from cli import parse_channel
    CONFIG['channel'] = parse_channel('NASA training - train_isolation_forest.py')

    train()
