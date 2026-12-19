
from pathlib import Path
import sys
import ast

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cli import get_available_channels

DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs" / "benchmark"

WINDOW_SIZE = 100
ROLLING_WINDOW = 100
HORIZON = 10
TRAIN_RATIO = 0.8

MIN_VALIDATION = WINDOW_SIZE + ROLLING_WINDOW
MIN_TRAIN = WINDOW_SIZE + HORIZON


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(
        DATA_DIR / "labeled_anomalies.csv"
    )

    rows = []

    for channel in get_available_channels():

        train = np.load(
            DATA_DIR / "train" / f"{channel}.npy",
            mmap_mode="r"
        )

        test = np.load(
            DATA_DIR / "test" / f"{channel}.npy",
            mmap_mode="r"
        )

        row = labels.loc[
            labels["chan_id"] == channel
        ].iloc[0]

        n_train = int(len(train) * TRAIN_RATIO)
        n_val = len(train) - n_train

        common_start = WINDOW_SIZE + ROLLING_WINDOW - 1
        common_end = len(test) - HORIZON

        common_samples = max(
            0, common_end - common_start + 1
        )

        intervals = ast.literal_eval(
            row["anomaly_sequences"]
        )

        target = np.asarray(
            train[:n_train, 0],
            dtype=np.float64
        )

        target_std = float(np.std(target))

        reasons = []

        if n_train < MIN_TRAIN:
            reasons.append("Training too short")

        if n_val < MIN_VALIDATION:
            reasons.append("Validation too short")

        if common_samples == 0:
            reasons.append("Test too short")

        if train.shape[1] != test.shape[1]:
            reasons.append("Feature mismatch")

        if len(test) != int(row["num_values"]):
            reasons.append("Annotation length mismatch")

        if not (
            np.isfinite(train).all()
            and np.isfinite(test).all()
        ):
            reasons.append("Non-finite data")

        valid_intervals = all(
            0 <= start <= end < len(test)
            for start, end in intervals
        )

        if not valid_intervals:
            reasons.append("Invalid annotation intervals")

        common_labels = np.zeros(
            common_samples,
            dtype=np.int8
        )

        if valid_intervals:
            for start, end in intervals:

                left = max(start, common_start)
                right = min(end, common_end)

                if left <= right:
                    common_labels[
                        left - common_start:
                        right - common_start + 1
                    ] = 1

        anomaly_count = int(common_labels.sum())

        if common_samples > 0:
            if anomaly_count == 0:
                reasons.append("No aligned anomalies")
            elif anomaly_count == common_samples:
                reasons.append("No aligned normal samples")

        rows.append({
            "channel": channel,
            "spacecraft": row["spacecraft"],
            "features": train.shape[1],
            "train_samples": n_train,
            "validation_samples": n_val,
            "test_samples": len(test),
            "common_test_samples": common_samples,
            "common_anomalies": anomaly_count,
            "target_std": target_std,
            "low_variance": target_std < 0.01,
            "eligible": len(reasons) == 0,
            "reason": "; ".join(reasons)
        })

    df = pd.DataFrame(rows)

    eligible = df[df["eligible"]]
    excluded = df[~df["eligible"]]

    print("=" * 65)
    print("NASA MULTICHANNEL ELIGIBILITY AUDIT")
    print("=" * 65)

    print("\nCONFIGURATION")
    print("Window size:", WINDOW_SIZE)
    print("Rolling window:", ROLLING_WINDOW)
    print("Forecast horizon:", HORIZON)
    print("Minimum validation:", MIN_VALIDATION)

    print("\nDATASET SUMMARY")
    print("Candidate channels:", len(df))
    print("Eligible channels:", len(eligible))
    print("Ineligible channels:", len(excluded))

    print("\nELIGIBLE BY SPACECRAFT")
    print(
        eligible.groupby("spacecraft")
        .size()
        .to_string()
    )

    print("\nINELIGIBLE CHANNELS")

    if excluded.empty:
        print("None")
    else:
        print(
            excluded[[
                "channel",
                "spacecraft",
                "train_samples",
                "validation_samples",
                "reason"
            ]].to_string(index=False)
        )

    print("\nLOW-VARIANCE CHANNELS")

    low_variance = df[df["low_variance"]]

    if low_variance.empty:
        print("None")
    else:
        print(
            low_variance[[
                "channel",
                "spacecraft",
                "target_std"
            ]].to_string(index=False)
        )

    print("\nEXPERIMENTAL CAMPAIGN")
    print("Training runs:", len(eligible) * 4)
    print("Evaluation runs:", len(eligible) * 5)
    print("Individual benchmarks:", len(eligible))

    path = OUTPUT_DIR / "channel_eligibility.csv"

    df.to_csv(path, index=False)

    print("\nAudit saved:", path)

    print("=" * 65)
    print("AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
