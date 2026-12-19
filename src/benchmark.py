from pathlib import Path
import ast
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)


ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

BENCHMARK_DIR = ROOT / "outputs" / "benchmark"

BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = "P-1"

MODELS = {
    "LSTM V1": "lstm",
    "LSTM V2": "lstm_v2",
    "Isolation Forest": "isolation_forest",
    "LSTM V3": "lstm_multihorizon",
    "LSTM Autoencoder": "lstm_autoencoder"
}

COLORS = {
    "LSTM V1": "#2563eb",
    "LSTM V2": "#16a34a",
    "Isolation Forest": "#9333ea",
    "LSTM V3": "#ea580c",
    "LSTM Autoencoder": "#dc2626"
}

REQUIRED_COLUMNS = [
    "sample_index",
    "anomaly_score",
    "ground_truth",
    "detected_anomaly"
]


def load_predictions():

    predictions = {}

    print("\nLOADING PREDICTIONS")

    for name, prefix in MODELS.items():

        path = (
            METRICS_DIR
            / f"{CHANNEL}_{prefix}_predictions.csv"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name}: missing columns {missing}"
            )

        df = df[REQUIRED_COLUMNS].copy()

        if not np.isfinite(df.to_numpy()).all():
            raise ValueError(
                f"{name}: non-finite values."
            )

        if not np.equal(
            df["sample_index"],
            np.floor(df["sample_index"])
        ).all():
            raise ValueError(
                f"{name}: non-integer indices."
            )

        df["sample_index"] = (
            df["sample_index"].astype(int)
        )

        if df["sample_index"].duplicated().any():
            raise ValueError(
                f"{name}: duplicate temporal indices."
            )

        for column in [
            "ground_truth",
            "detected_anomaly"
        ]:

            if not df[column].isin([0, 1]).all():
                raise ValueError(
                    f"{name}: invalid binary labels."
                )

        df = df.sort_values(
            "sample_index"
        ).reset_index(drop=True)

        predictions[name] = df

        print(
            f"{name:20s} "
            f"| Samples: {len(df):5d} "
            f"| Start: {df['sample_index'].min():4d} "
            f"| End: {df['sample_index'].max():4d}"
        )

    return predictions


def align_predictions(predictions):

    common_indices = None

    for df in predictions.values():

        indices = df[
            "sample_index"
        ].to_numpy()

        if common_indices is None:

            common_indices = indices

        else:

            common_indices = np.intersect1d(
                common_indices,
                indices
            )

    if len(common_indices) == 0:
        raise RuntimeError(
            "No common temporal indices."
        )

    aligned = {}

    reference_labels = None

    for name, df in predictions.items():

        aligned_df = (
            df.set_index("sample_index")
            .loc[common_indices]
            .reset_index()
        )

        labels = aligned_df[
            "ground_truth"
        ].to_numpy(dtype=int)

        if reference_labels is None:

            reference_labels = labels

        else:

            np.testing.assert_array_equal(
                reference_labels,
                labels,
                err_msg=f"Label mismatch: {name}"
            )

        aligned[name] = aligned_df

    print("\nTEMPORAL ALIGNMENT")

    print("Common samples:", len(common_indices))
    print("First index:", common_indices[0])
    print("Last index:", common_indices[-1])

    print(
        "Anomalous samples:",
        int(reference_labels.sum())
    )

    print(
        "Normal samples:",
        int((reference_labels == 0).sum())
    )

    print(
        "Continuous indices:",
        bool(np.all(np.diff(common_indices) == 1))
    )

    print("Ground truth consistency: PASSED")

    return (
        aligned,
        common_indices,
        reference_labels
    )


def load_events():

    path = (
        ROOT / "data" / "raw"
        / "labeled_anomalies.csv"
    )

    annotations = pd.read_csv(path)

    row = annotations.loc[
        annotations["chan_id"] == CHANNEL
    ].iloc[0]

    intervals = ast.literal_eval(
        row["anomaly_sequences"]
    )

    return sorted(intervals)


def validate_ground_truth(
    indices,
    labels,
    intervals
):

    expected = np.zeros(
        len(indices),
        dtype=int
    )

    for start, end in intervals:

        expected[
            (indices >= start)
            & (indices <= end)
        ] = 1

    np.testing.assert_array_equal(
        expected,
        labels,
        err_msg="NASA annotation mismatch."
    )

    print("NASA annotations verification: PASSED")


def calculate_point_metrics(
    y_true,
    y_pred,
    scores
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "evaluated_samples": int(len(y_true)),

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
        ),

        "false_alarms_per_1000_normal_samples": (
            float(1000 * fp / max(fp + tn, 1))
        )
    }


def calculate_event_metrics(
    name,
    indices,
    y_pred,
    intervals
):

    events = []

    for event_id, (start, end) in enumerate(
        intervals,
        start=1
    ):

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

        previous_mask = indices == start - 1

        alarm_already_active = (
            bool(y_pred[previous_mask][0])
            if previous_mask.any()
            else None
        )

        events.append({
            "model": name,

            "event": f"A{event_id}",

            "start": int(start),
            "end": int(end),

            "event_length": int(end - start + 1),

            "evaluated_event_samples": int(
                mask.sum()
            ),

            "detected": bool(detected),

            "detected_samples": int(
                len(detected_indices)
            ),

            "delay_samples": (
                int(detected_indices[0] - start)
                if detected
                else None
            ),

            "event_coverage": float(
                y_pred[mask].mean()
            ),

            "alarm_active_before_event": (
                alarm_already_active
            )
        })

    detected_events = [
        event
        for event in events
        if event["detected"]
    ]

    delays = [
        event["delay_samples"]
        for event in detected_events
    ]

    summary = {
        "total_events": len(events),

        "detected_events": len(detected_events),

        "event_recall": (
            len(detected_events) / len(events)
            if events else 0.0
        ),

        "mean_detection_delay_samples": (
            float(np.mean(delays))
            if delays else None
        ),

        "mean_event_coverage": (
            float(np.mean([
                event["event_coverage"]
                for event in events
            ]))
            if events else 0.0
        )
    }

    return summary, events


def plot_roc_curves(
    aligned,
    y_true
):

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    for name, df in aligned.items():

        scores = df[
            "anomaly_score"
        ].to_numpy()

        fpr, tpr, _ = roc_curve(
            y_true,
            scores
        )

        auc = roc_auc_score(
            y_true,
            scores
        )

        ax.plot(
            fpr,
            tpr,
            color=COLORS[name],
            linewidth=2,
            label=f"{name} (AUC={auc:.4f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random baseline"
    )

    ax.set_title(
        f"ROC Curve Comparison | {CHANNEL}"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"{CHANNEL}_benchmark_roc.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_precision_recall(
    aligned,
    y_true
):

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    for name, df in aligned.items():

        scores = df[
            "anomaly_score"
        ].to_numpy()

        precision, recall, _ = (
            precision_recall_curve(
                y_true,
                scores
            )
        )

        ap = average_precision_score(
            y_true,
            scores
        )

        ax.plot(
            recall,
            precision,
            color=COLORS[name],
            linewidth=2,
            label=f"{name} (AP={ap:.4f})"
        )

    prevalence = float(y_true.mean())

    ax.axhline(
        prevalence,
        color="gray",
        linestyle="--",
        label=f"Prevalence={prevalence:.4f}"
    )

    ax.set_title(
        f"Precision-Recall Comparison | {CHANNEL}"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"{CHANNEL}_benchmark_pr.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_confusion_matrices(
    aligned,
    y_true
):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 10)
    )

    for ax, (name, df) in zip(
        axes.ravel(),
        aligned.items()
    ):

        y_pred = df[
            "detected_anomaly"
        ].to_numpy(dtype=int)

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        normalized = (
            matrix
            / np.maximum(
                matrix.sum(axis=1, keepdims=True),
                1
            )
        )

        ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    (
                        f"{matrix[i, j]}\n"
                        f"{normalized[i, j]:.1%}"
                    ),
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=(
                        "white"
                        if normalized[i, j] > 0.5
                        else "black"
                    )
                )

        ax.set_title(name)

        ax.set_xticks(
            [0, 1],
            ["Normal", "Anomaly"]
        )

        ax.set_yticks(
            [0, 1],
            ["Normal", "Anomaly"]
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    axes.ravel()[-1].axis("off")

    fig.suptitle(
        f"Confusion Matrices | {CHANNEL}",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"{CHANNEL}_benchmark_confusion.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_metric_comparison(summary_df):

    metrics = [
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "Average Precision"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("false_positive_rate", "False Positive Rate")
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10)
    )

    names = summary_df["model"].tolist()

    colors = [
        COLORS[name]
        for name in names
    ]

    for ax, (column, title) in zip(
        axes.ravel(),
        metrics
    ):

        values = summary_df[column].to_numpy()

        bars = ax.barh(
            names,
            values,
            color=colors
        )

        ax.invert_yaxis()

        ax.set_title(title)
        ax.set_xlim(0, 1.15)

        ax.bar_label(
            bars,
            labels=[
                f"{value:.4f}"
                for value in values
            ],
            padding=4
        )

        ax.grid(
            axis="x",
            alpha=0.25
        )

        if column == "roc_auc":

            ax.axvline(
                0.5,
                color="gray",
                linestyle="--"
            )

    fig.suptitle(
        f"Anomaly Detection Benchmark | {CHANNEL}",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"{CHANNEL}_benchmark_metrics.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_detection_timeline(
    aligned,
    indices,
    y_true,
    intervals
):

    fig, axes = plt.subplots(
        len(aligned) + 1,
        1,
        figsize=(17, 12),
        sharex=True
    )

    axes[0].fill_between(
        indices,
        0,
        y_true,
        step="mid",
        color="red",
        alpha=0.6
    )

    axes[0].set_title("NASA Ground Truth")

    for ax, (name, df) in zip(
        axes[1:],
        aligned.items()
    ):

        y_pred = df[
            "detected_anomaly"
        ].to_numpy()

        ax.fill_between(
            indices,
            0,
            y_pred,
            step="mid",
            color=COLORS[name],
            alpha=0.8
        )

        ax.set_title(name)

    for ax in axes:

        ax.set_ylim(-0.05, 1.1)
        ax.set_yticks([0, 1])

        for start, end in intervals:

            ax.axvspan(
                start,
                end,
                color="red",
                alpha=0.09
            )

        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Sample index")

    fig.suptitle(
        f"Detection Timeline | {CHANNEL}",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"{CHANNEL}_benchmark_timeline.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_event_coverage(events_df):

    pivot = events_df.pivot(
        index="model",
        columns="event",
        values="event_coverage"
    )

    pivot = pivot.reindex(
        list(MODELS.keys())
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    image = ax.imshow(
        pivot.to_numpy(),
        cmap="YlGn",
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(pivot.columns)),
        pivot.columns
    )

    ax.set_yticks(
        range(len(pivot.index)),
        pivot.index
    )

    for i in range(len(pivot.index)):

        for j in range(len(pivot.columns)):

            value = pivot.iloc[i, j]

            ax.text(
                j,
                i,
                (
                    f"{value:.1%}"
                    if pd.notna(value)
                    else "N/A"
                ),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > 0.65
                    else "black"
                )
            )

    ax.set_title(
        f"Event Coverage Comparison | {CHANNEL}"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Event coverage"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"{CHANNEL}_benchmark_event_coverage.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def benchmark():

    print("=" * 65)
    print("NASA SPACECRAFT - HARMONIZED BENCHMARK")
    print("=" * 65)

    print("Channel:", CHANNEL)
    print("Models:", len(MODELS))

    predictions = load_predictions()

    aligned, indices, y_true = (
        align_predictions(predictions)
    )

    intervals = load_events()

    validate_ground_truth(
        indices,
        y_true,
        intervals
    )

    if len(np.unique(y_true)) != 2:
        raise RuntimeError(
            "Both classes are required for ROC-AUC."
        )

    summary = []
    all_events = []

    combined = pd.DataFrame({
        "sample_index": indices,
        "ground_truth": y_true
    })

    print("\nEVALUATING MODELS")

    for name, df in aligned.items():

        scores = df[
            "anomaly_score"
        ].to_numpy()

        y_pred = df[
            "detected_anomaly"
        ].to_numpy(dtype=int)

        point_metrics = calculate_point_metrics(
            y_true,
            y_pred,
            scores
        )

        event_metrics, events = (
            calculate_event_metrics(
                name,
                indices,
                y_pred,
                intervals
            )
        )

        summary.append({
            "model": name,
            "channel": CHANNEL,
            **point_metrics,
            **event_metrics
        })

        all_events.extend(events)

        prefix = MODELS[name]

        combined[
            f"{prefix}_score"
        ] = scores

        combined[
            f"{prefix}_prediction"
        ] = y_pred

        print(
            f"{name:20s} "
            f"| AUC: {point_metrics['roc_auc']:.4f} "
            f"| F1: {point_metrics['f1']:.4f} "
            f"| FPR: "
            f"{point_metrics['false_positive_rate']:.4f}"
        )

    summary_df = pd.DataFrame(summary)

    events_df = pd.DataFrame(all_events)

    summary_df.to_csv(
        BENCHMARK_DIR
        / f"{CHANNEL}_benchmark_summary.csv",
        index=False
    )

    events_df.to_csv(
        BENCHMARK_DIR
        / f"{CHANNEL}_benchmark_events.csv",
        index=False
    )

    combined.to_csv(
        BENCHMARK_DIR
        / f"{CHANNEL}_benchmark_predictions.csv",
        index=False
    )

    report = {
        "channel": CHANNEL,

        "models": len(MODELS),

        "common_samples": int(len(indices)),

        "first_index": int(indices[0]),

        "last_index": int(indices[-1]),

        "ground_truth_anomalies": int(
            y_true.sum()
        ),

        "anomaly_prevalence": float(
            y_true.mean()
        ),

        "threshold_policy": (
            "Original calibrated predictions preserved"
        ),

        "results": summary
    }

    with open(
        BENCHMARK_DIR
        / f"{CHANNEL}_benchmark_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nPOINT-LEVEL METRICS")

    print(
        summary_df[[
            "model",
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

    print("\nEVENT-LEVEL METRICS")

    print(
        summary_df[[
            "model",
            "detected_events",
            "total_events",
            "event_recall",
            "mean_event_coverage",
            "mean_detection_delay_samples"
        ]]
        .round(6)
        .to_string(index=False)
    )

    print("\nMODEL RANKING")

    for metric in [
        "roc_auc",
        "average_precision",
        "f1",
        "recall",
        "precision"
    ]:

        winner = summary_df.loc[
            summary_df[metric].idxmax()
        ]

        print(
            f"Best {metric:20s}: "
            f"{winner['model']} "
            f"({winner[metric]:.6f})"
        )

    print("\nGENERATING FIGURES")

    plot_roc_curves(
        aligned,
        y_true
    )

    plot_precision_recall(
        aligned,
        y_true
    )

    plot_confusion_matrices(
        aligned,
        y_true
    )

    plot_metric_comparison(
        summary_df
    )

    plot_detection_timeline(
        aligned,
        indices,
        y_true,
        intervals
    )

    plot_event_coverage(
        events_df
    )

    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETED")
    print("=" * 65)

    print("Results directory:", BENCHMARK_DIR)
    print("Figures directory:", FIGURES_DIR)

    print("CSV files generated: 3")
    print("JSON files generated: 1")
    print("Figures generated: 6")


if __name__ == "__main__":
    from cli import parse_channel
    CHANNEL = parse_channel('NASA evaluation - benchmark.py')

    benchmark()
