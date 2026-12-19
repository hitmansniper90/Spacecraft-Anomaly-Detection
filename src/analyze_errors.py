from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

CHANNEL = "P-1"

METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

df = pd.read_csv(
    METRICS_DIR / f"{CHANNEL}_lstm_predictions.csv"
)

normal = df.loc[
    df["ground_truth"] == 0,
    "anomaly_score"
]

anomalous = df.loc[
    df["ground_truth"] == 1,
    "anomaly_score"
]

print("=" * 60)
print("LSTM ERROR DISTRIBUTION ANALYSIS")
print("=" * 60)

print("\nNORMAL SAMPLES")
print(normal.describe(
    percentiles=[0.90, 0.95, 0.99]
))

print("\nANOMALOUS SAMPLES")
print(anomalous.describe(
    percentiles=[0.90, 0.95, 0.99]
))

print("\nMEAN ERROR RATIO")
print(
    f"Anomalous / Normal: "
    f"{anomalous.mean() / normal.mean():.6f}"
)

print("\nTEMPORAL SCORE ANALYSIS")

results = []

for window in [1, 5, 10, 25, 50, 100]:

    rolling = df["anomaly_score"].rolling(
        window=window,
        min_periods=window
    )

    scores = {
        "mean": rolling.mean(),
        "max": rolling.max(),
        "std": rolling.std(ddof=0)
    }

    for method, score in scores.items():

        valid = score.notna()

        y_true = df.loc[
            valid, "ground_truth"
        ]

        if score[valid].nunique() < 2:
            continue

        auc = roc_auc_score(
            y_true,
            score[valid]
        )

        results.append({
            "window": window,
            "method": method,
            "roc_auc": auc
        })

        print(
            f"Window: {window:3d} | "
            f"Method: {method:4s} | "
            f"ROC-AUC: {auc:.6f}"
        )

pd.DataFrame(results).to_csv(
    METRICS_DIR / f"{CHANNEL}_error_analysis.csv",
    index=False
)

bins = np.linspace(
    0,
    df["anomaly_score"].max(),
    60
)

plt.figure(figsize=(12, 6))

plt.hist(
    normal,
    bins=bins,
    density=True,
    alpha=0.55,
    label="Normal samples"
)

plt.hist(
    anomalous,
    bins=bins,
    density=True,
    alpha=0.55,
    label="Anomalous samples"
)

plt.title(
    f"Prediction Error Distribution | {CHANNEL}"
)

plt.xlabel("Absolute prediction error")
plt.ylabel("Probability density")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

figure_path = (
    FIGURES_DIR
    / f"{CHANNEL}_error_distribution.png"
)

plt.savefig(figure_path, dpi=200)
plt.close()

print("\nFigure saved:", figure_path)
print("Error analysis completed.")
