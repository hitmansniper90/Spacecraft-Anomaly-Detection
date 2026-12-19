
from pathlib import Path
import ast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = pd.read_csv(
    DATA_DIR / "labeled_anomalies.csv"
)


def visualize_channel(channel):

    row = LABELS.loc[
        LABELS["chan_id"] == channel
    ].iloc[0]

    spacecraft = row["spacecraft"]

    train = np.load(
        DATA_DIR / "train" / f"{channel}.npy",
        allow_pickle=False
    )

    test = np.load(
        DATA_DIR / "test" / f"{channel}.npy",
        allow_pickle=False
    )

    intervals = ast.literal_eval(
        row["anomaly_sequences"]
    )

    train_signal = train[:, 0]
    test_signal = test[:, 0]

    fig, axes = plt.subplots(
        3, 1, figsize=(16, 11)
    )

    fig.suptitle(
        f"NASA Spacecraft Telemetry | "
        f"{spacecraft} | Channel {channel}",
        fontsize=16,
        fontweight="bold"
    )

    # Training telemetry
    axes[0].plot(
        train_signal,
        color="royalblue",
        linewidth=0.8
    )

    axes[0].set_title("Training Telemetry")
    axes[0].set_ylabel("Normalized value")
    axes[0].set_xlabel("Sample index")
    axes[0].grid(alpha=0.25)

    # Testing telemetry
    axes[1].plot(
        test_signal,
        color="royalblue",
        linewidth=0.8,
        label="Telemetry"
    )

    for i, (start, end) in enumerate(intervals):

        axes[1].axvspan(
            start,
            end,
            color="red",
            alpha=0.25,
            label="Labeled anomaly" if i == 0 else None
        )

    axes[1].set_title(
        "Testing Telemetry with Labeled Anomalies"
    )

    axes[1].set_xlabel("Sample index")
    axes[1].set_ylabel("Normalized value")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    # Signal distribution
    axes[2].hist(
        train_signal,
        bins=60,
        density=True,
        alpha=0.65,
        color="royalblue",
        label="Training"
    )

    axes[2].hist(
        test_signal,
        bins=60,
        density=True,
        alpha=0.45,
        color="orange",
        label="Testing"
    )

    axes[2].set_title("Telemetry Distribution")
    axes[2].set_xlabel("Normalized value")
    axes[2].set_ylabel("Density")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    plt.tight_layout()

    output_file = (
        OUTPUT_DIR / f"{spacecraft}_{channel}_analysis.png"
    )

    fig.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight"
    )

    print(f"[OK] {spacecraft} - {channel}")
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    print(f"Anomaly events: {len(intervals)}")
    print(f"Saved to: {output_file}")

    plt.close(fig)


if __name__ == "__main__":

    channels = ["P-1", "S-1", "E-1", "M-1"]

    for channel in channels:
        visualize_channel(channel)

    print("\nVisualization completed.")
