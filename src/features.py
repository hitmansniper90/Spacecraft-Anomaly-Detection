import numpy as np
import pandas as pd

from preprocessing import load_channel


FEATURE_NAMES = [
    "mean",
    "std",
    "min",
    "max",
    "range",
    "median",
    "rms",
    "mean_abs_diff",
    "trend"
]


def extract_features(data, window_size=100):

    signal = np.asarray(
        data[:, 0],
        dtype=np.float64
    )

    if window_size < 2:
        raise ValueError("Invalid window size.")

    if len(signal) < window_size:
        raise ValueError("Insufficient data.")

    windows = np.lib.stride_tricks.sliding_window_view(
        signal,
        window_size
    )

    time = np.arange(
        window_size,
        dtype=np.float64
    )

    centered_time = time - time.mean()

    denominator = np.sum(centered_time ** 2)

    trend = (
        windows @ centered_time
    ) / denominator

    features = np.column_stack([
        windows.mean(axis=1),
        windows.std(axis=1),
        windows.min(axis=1),
        windows.max(axis=1),
        np.ptp(windows, axis=1),
        np.median(windows, axis=1),
        np.sqrt(
            np.mean(windows ** 2, axis=1)
        ),
        np.mean(
            np.abs(np.diff(windows, axis=1)),
            axis=1
        ),
        trend
    ])

    indices = np.arange(
        window_size - 1,
        len(signal)
    )

    return (
        features.astype(np.float32),
        indices
    )


if __name__ == "__main__":

    data = load_channel("P-1")

    print("=" * 60)
    print("TEMPORAL FEATURE EXTRACTION")
    print("=" * 60)

    print("Channel:", data["channel"])
    print("Window size:", 100)
    print("Number of features:", len(FEATURE_NAMES))

    for split in ["train", "val", "test"]:

        features, indices = extract_features(
            data[split],
            window_size=100
        )

        print(f"\n{split.upper()}")
        print("Features shape:", features.shape)
        print("Indices shape:", indices.shape)
        print("First index:", indices[0])
        print("Last index:", indices[-1])
        print("Finite values:", np.isfinite(features).all())

        if split == "train":

            df = pd.DataFrame(
                features,
                columns=FEATURE_NAMES
            )

            print("\nFEATURE STATISTICS")
            print(df.describe().round(4))

        if split == "test":

            labels = data["test_labels"][indices]

            print("Labels shape:", labels.shape)
            print("Anomaly points:", labels.sum())

    print("\nFeature extraction completed.")
