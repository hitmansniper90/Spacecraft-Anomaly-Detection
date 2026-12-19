
from pathlib import Path
import ast

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
LABELS_FILE = DATA_DIR / "labeled_anomalies.csv"

OUTPUT_DIR = ROOT / "outputs" / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_dataset():

    labels = pd.read_csv(LABELS_FILE)
    records = []

    print("=" * 60)
    print("NASA SPACECRAFT TELEMETRY - DATASET INSPECTION")
    print("=" * 60)

    for _, row in labels.iterrows():

        channel = row["chan_id"]
        spacecraft = row["spacecraft"]

        train_path = TRAIN_DIR / f"{channel}.npy"
        test_path = TEST_DIR / f"{channel}.npy"

        if not train_path.exists() or not test_path.exists():
            print(f"[ERROR] Missing files: {channel}")
            continue

        train = np.load(train_path, allow_pickle=False)
        test = np.load(test_path, allow_pickle=False)

        intervals = ast.literal_eval(
            row["anomaly_sequences"]
        )

        anomaly_mask = np.zeros(len(test), dtype=bool)

        valid_intervals = True

        for start, end in intervals:

            if not (0 <= start <= end < len(test)):
                valid_intervals = False
                continue

            anomaly_mask[start:end + 1] = True

        anomaly_points = int(anomaly_mask.sum())

        nan_count = int(
            np.isnan(train).sum()
            + np.isnan(test).sum()
        )

        inf_count = int(
            np.isinf(train).sum()
            + np.isinf(test).sum()
        )

        records.append({
            "channel": channel,
            "spacecraft": spacecraft,
            "train_samples": len(train),
            "test_samples": len(test),
            "train_features": train.shape[1],
            "test_features": test.shape[1],
            "anomaly_events": len(intervals),
            "anomaly_points": anomaly_points,
            "anomaly_ratio_pct":
                100 * anomaly_points / len(test),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "valid_intervals": valid_intervals,
            "length_matches_labels":
                len(test) == row["num_values"],
            "features_match":
                train.shape[1] == test.shape[1],
            "train_mean": np.mean(train[:, 0]),
            "train_std": np.std(train[:, 0]),
            "train_min": np.min(train[:, 0]),
            "train_max": np.max(train[:, 0]),
        })

        print(
            f"[OK] {spacecraft:4s} | "
            f"{channel:5s} | "
            f"Train: {len(train):6d} | "
            f"Test: {len(test):6d} | "
            f"Features: {train.shape[1]:2d}"
        )

    if not records:
        raise RuntimeError("No valid channels found.")

    report = pd.DataFrame(records)

    print("\n" + "=" * 60)
    print("GLOBAL DATASET SUMMARY")
    print("=" * 60)

    print("Expected channels:", len(labels))
    print("Loaded channels:", len(report))
    print("Training samples:", report["train_samples"].sum())
    print("Testing samples:", report["test_samples"].sum())
    print("Anomaly events:", report["anomaly_events"].sum())
    print("Anomaly points:", report["anomaly_points"].sum())
    print("NaN values:", report["nan_count"].sum())
    print("Infinite values:", report["inf_count"].sum())

    print(
        "Invalid annotation intervals:",
        (~report["valid_intervals"]).sum()
    )

    print(
        "Length mismatches:",
        (~report["length_matches_labels"]).sum()
    )

    print(
        "Feature mismatches:",
        (~report["features_match"]).sum()
    )

    print("\nFEATURE DISTRIBUTION:")
    print(
        report.groupby(
            ["spacecraft", "train_features"]
        ).size()
    )

    print("\nSUMMARY BY SPACECRAFT:")

    summary = report.groupby("spacecraft").agg(
        channels=("channel", "count"),
        train_samples=("train_samples", "sum"),
        test_samples=("test_samples", "sum"),
        anomaly_events=("anomaly_events", "sum"),
        anomaly_points=("anomaly_points", "sum"),
    )

    print(summary.to_string())

    output_file = OUTPUT_DIR / "dataset_inspection.csv"
    report.to_csv(output_file, index=False)

    print(f"\nReport saved to: {output_file}")


if __name__ == "__main__":
    inspect_dataset()