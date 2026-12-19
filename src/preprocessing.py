from pathlib import Path
import ast

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"


def load_channel(channel, train_ratio=0.8):

    if not 0 < train_ratio < 1:
        raise ValueError("Invalid training ratio.")

    train_raw = np.load(
        DATA_DIR / "train" / f"{channel}.npy",
        allow_pickle=False
    )

    test_raw = np.load(
        DATA_DIR / "test" / f"{channel}.npy",
        allow_pickle=False
    )

    labels = pd.read_csv(
        DATA_DIR / "labeled_anomalies.csv"
    )

    row = labels.loc[
        labels["chan_id"] == channel
    ].iloc[0]

    intervals = ast.literal_eval(
        row["anomaly_sequences"]
    )

    # Chronological split
    split_idx = int(len(train_raw) * train_ratio)

    train = train_raw[:split_idx]
    val = train_raw[split_idx:]

    # Fit only on training data
    scaler = StandardScaler()
    scaler.fit(train)

    train = scaler.transform(train).astype(np.float32)
    val = scaler.transform(val).astype(np.float32)
    test = scaler.transform(test_raw).astype(np.float32)

    # Generate ground-truth labels
    test_labels = np.zeros(
        len(test), dtype=np.int64
    )

    for start, end in intervals:
        if not 0 <= start <= end < len(test):
            raise ValueError("Invalid anomaly interval.")

        test_labels[start:end + 1] = 1

    return {
        "channel": channel,
        "spacecraft": row["spacecraft"],
        "train": train,
        "val": val,
        "test": test,
        "test_labels": test_labels,
        "scaler": scaler,
        "input_size": train.shape[1],
    }


if __name__ == "__main__":

    data = load_channel("P-1")

    print("Channel:", data["channel"])
    print("Spacecraft:", data["spacecraft"])
    print("Train shape:", data["train"].shape)
    print("Validation shape:", data["val"].shape)
    print("Test shape:", data["test"].shape)
    print("Labels shape:", data["test_labels"].shape)
    print("Anomaly points:", data["test_labels"].sum())
    print("Input size:", data["input_size"])
    print("Data type:", data["train"].dtype)

    print("\nTarget normalization:")
    print("Mean:", data["train"][:, 0].mean())
    print("Std:", data["train"][:, 0].std())
