from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MODELS = {
    "LSTM V1": "lstm",
    "LSTM V2": "lstm_v2",
    "Isolation Forest": "isolation_forest",
    "LSTM V3": "lstm_multihorizon",
    "LSTM Autoencoder": "lstm_autoencoder",
}
POINT_METRICS = (
    "accuracy", "precision", "recall", "f1", "roc_auc",
    "average_precision", "false_positive_rate",
)
COUNTS = ("true_positives", "false_positives", "false_negatives", "true_negatives")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, message):
    require(np.isclose(x, y, rtol=1e-6, atol=1e-8, equal_nan=True), message)


def ratio(num, den):
    return float(num / den) if den else 0.0


def point_metrics(tp, fp, fn, tn):
    return {
        "accuracy": ratio(tp + tn, tp + fp + fn + tn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
    }


def read_inputs(args):
    """Allow a local project tree or the Windows-generated ZIP without extraction."""
    if args.archive:
        with zipfile.ZipFile(args.archive) as z:
            files = {}
            for name in z.namelist():
                key = name.replace("\\", "/").rsplit("/", 1)[-1]
                if key.endswith(".csv"):
                    require(key not in files, f"Duplicate archive entry: {key}")
                    files[key] = pd.read_csv(z.open(name))
        labels = files.pop("labeled_anomalies.csv")
        eligibility = files.pop("channel_eligibility.csv")
    else:
        folder = args.benchmark_dir
        files = {
            p.name: pd.read_csv(p)
            for pattern in ("*_benchmark_summary.csv", "*_benchmark_events.csv",
                            "*_benchmark_predictions.csv")
            for p in folder.glob(pattern)
        }
        labels = pd.read_csv(args.annotations)
        eligibility = pd.read_csv(folder / "channel_eligibility.csv")
    return files, labels, eligibility


def audit(files, labels, eligibility):
    eligible = eligibility.loc[eligibility["eligible"] == True].copy()
    require(not eligible.channel.duplicated().any(), "Duplicate eligible channel")
    expected = set(eligible.channel)
    require(expected, "No eligible channels")
    for suffix in ("summary", "events", "predictions"):
        ending = f"_benchmark_{suffix}.csv"
        found = {name[:-len(ending)] for name in files if name.endswith(ending)}
        require(found == expected,
                f"{suffix}: missing={sorted(expected-found)} extra={sorted(found-expected)}")
    summaries, events = [], []
    for channel in sorted(expected):
        meta = eligible.loc[eligible.channel == channel].iloc[0]
        annotation = labels.loc[labels.chan_id == channel]
        require(len(annotation) == 1, f"{channel}: ambiguous annotations")
        annotation = annotation.iloc[0]
        require(annotation.spacecraft == meta.spacecraft, f"{channel}: spacecraft mismatch")
        spans = [tuple(x) for x in ast.literal_eval(annotation.anomaly_sequences)]
        require(all(0 <= start <= end < int(annotation.num_values) for start, end in spans),
                f"{channel}: invalid annotation range")
        prefix = channel + "_benchmark_"
        s, e, p = (files[prefix + k + ".csv"] for k in ("summary", "events", "predictions"))
        require(len(s) == len(MODELS) and set(s.model) == set(MODELS)
                and s.channel.eq(channel).all(), f"{channel}: invalid model summary")
        require(set(e.model) == set(MODELS), f"{channel}: invalid event models")
        indices = p.sample_index.to_numpy()
        require(len(indices) and np.all(np.diff(indices) == 1)
                and indices[0] >= 0 and indices[-1] < int(annotation.num_values),
                f"{channel}: invalid time alignment")
        require(len(indices) == int(meta.common_test_samples), f"{channel}: sample count mismatch")
        truth = np.zeros(len(indices), dtype=bool)
        for start, end in spans:
            truth |= (indices >= start) & (indices <= end)
        require(np.array_equal(p.ground_truth.to_numpy(), truth), f"{channel}: ground truth mismatch")
        require(truth.sum() == int(meta.common_anomalies), f"{channel}: anomaly count mismatch")
        require(0 < truth.sum() < len(truth), f"{channel}: ROC-AUC undefined")
        for model, column in MODELS.items():
            row = s.loc[s.model == model].iloc[0]
            pred = p[column + "_prediction"].to_numpy()
            score = p[column + "_score"].to_numpy()
            require(np.isin(pred, [0, 1]).all() and np.isfinite(score).all(),
                    f"{channel}/{model}: invalid prediction or score")
            pred = pred.astype(bool)
            tp, fp, fn, tn = map(int, [(truth & pred).sum(), (~truth & pred).sum(),
                                      (truth & ~pred).sum(), (~truth & ~pred).sum()])
            checks = dict(zip(COUNTS, (tp, fp, fn, tn)))
            checks.update(point_metrics(tp, fp, fn, tn))
            checks.update(evaluated_samples=len(truth), ground_truth_anomalies=tp + fn,
                          predicted_anomalies=tp + fp, roc_auc=roc_auc_score(truth, score),
                          average_precision=average_precision_score(truth, score))
            for key, value in checks.items():
                close(row[key], value, f"{channel}/{model}: inconsistent {key}")
            event_rows = e[e.model == model]
            visible = [(a, b) for a, b in spans if ((indices >= a) & (indices <= b)).any()]
            require(sorted(zip(event_rows.start, event_rows.end)) == sorted(visible),
                    f"{channel}/{model}: event interval mismatch")
            for event in event_rows.itertuples():
                mask = (indices >= event.start) & (indices <= event.end)
                alerts = indices[mask & pred]
                close(event.event_length, event.end - event.start + 1,
                      f"{channel}/{model}: event length")
                close(event.evaluated_event_samples, mask.sum(), f"{channel}/{model}: event samples")
                close(event.detected_samples, len(alerts), f"{channel}/{model}: event alerts")
                close(event.event_coverage, len(alerts) / mask.sum(), f"{channel}/{model}: coverage")
                require(bool(event.detected) == bool(len(alerts)), f"{channel}/{model}: detection")
                delay = int(alerts[0] - event.start) if len(alerts) else np.nan
                close(event.delay_samples, delay, f"{channel}/{model}: event delay")
                before = bool(pred[indices == event.start - 1].any())
                require(bool(event.alarm_active_before_event) == before,
                        f"{channel}/{model}: pre-event alarm flag")
            close(row.total_events, len(event_rows), f"{channel}/{model}: event count")
            close(row.detected_events, event_rows.detected.sum(), f"{channel}/{model}: detected count")
            close(row.event_recall, event_rows.detected.mean(), f"{channel}/{model}: event recall")
            close(row.mean_event_coverage, event_rows.event_coverage.mean(),
                  f"{channel}/{model}: event coverage")
            close(row.mean_detection_delay_samples, event_rows.delay_samples.mean(),
                  f"{channel}/{model}: mean delay")
        attributes = dict(spacecraft=meta.spacecraft, low_variance=bool(meta.low_variance))
        summaries.append(s.assign(**attributes))
        events.append(e.assign(channel=channel, **attributes))
    return pd.concat(summaries, ignore_index=True), pd.concat(events, ignore_index=True)


def aggregate(s, e, group_columns):
    rows = []
    for key, group in s.groupby(group_columns, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_columns, key))
        subset = e
        for field, value in row.items():
            subset = subset[subset[field] == value]
        counts = group[list(COUNTS)].sum()
        tp, fp, fn, tn = (int(counts[c]) for c in COUNTS)
        detected = subset[subset.detected]
        row.update(channels=group.channel.nunique(), evaluated_samples=int(tp + fp + fn + tn),
                   anomalous_samples=int(tp + fn),
                   macro_anomaly_prevalence=float((group.ground_truth_anomalies /
                                                  group.evaluated_samples).mean()),
                   micro_anomaly_prevalence=ratio(tp + fn, tp + fp + fn + tn))
        row.update({c: int(counts[c]) for c in COUNTS})
        for metric in POINT_METRICS:
            row["macro_" + metric] = float(group[metric].mean())
            row["median_" + metric] = float(group[metric].median())
            row["std_" + metric] = float(group[metric].std(ddof=1))
        row.update({"micro_" + k: v for k, v in point_metrics(tp, fp, fn, tn).items()})
        # Scores have different scales across sensors: do not pool them for a micro AUC/AP.
        row.update(
            macro_event_recall=float(group.event_recall.mean()),
            total_events=len(subset), detected_events=len(detected),
            event_recall=ratio(len(detected), len(subset)),
            undetected_events=len(subset) - len(detected),
            mean_event_coverage=float(subset.event_coverage.mean()),
            mean_detection_delay_samples=float(detected.delay_samples.mean()),
            median_detection_delay_samples=float(detected.delay_samples.median()),
            events_with_preexisting_alarm=int(detected.alarm_active_before_event.sum()),
            detected_without_preexisting_alarm=int((~detected.alarm_active_before_event).sum()),
            partial_events=int((subset.event_length != subset.evaluated_event_samples).sum()),
            channels_auc_below_random=int((group.roc_auc < 0.5).sum()),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def win_counts(s):
    rows = []
    for metric in ("roc_auc", "average_precision", "f1"):
        for channel, group in s.groupby("channel"):
            # Equal maxima share one win (rather than inflating counts).
            winners = group.loc[np.isclose(group[metric], group[metric].max(),
                                           rtol=0, atol=1e-12), "model"]
            for model in winners:
                rows.append(dict(channel=channel, metric=metric, model=model,
                                 tied=len(winners) > 1, win_credit=1 / len(winners)))
    return pd.DataFrame(rows)


def figures(global_summary, by_mission, channel_results, out):
    names = list(MODELS)
    palette = ["#3884bd", "#e18b37", "#39986a", "#8b69b0", "#ca5c67"]
    data = global_summary.set_index("model").loc[names]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, title in zip(axes, ["macro_roc_auc", "macro_average_precision", "macro_f1"],
                                 ["ROC-AUC", "Average precision", "F1-score"]):
        bars = ax.barh(names, data[metric], color=palette)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("NASA telemetry | Macro-average across eligible channels")
    fig.tight_layout()
    fig.savefig(out / "global_point_metrics.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, color in zip(names, palette):
        r = data.loc[name]
        ax.scatter(r.macro_false_positive_rate, r.macro_recall, s=90, color=color, label=name)
    ax.set(xlabel="Macro false-positive rate", ylabel="Macro recall", xlim=(0, 1), ylim=(0, 1),
           title="Detection trade-off at the calibrated thresholds")
    ax.grid(alpha=.2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "global_recall_fpr.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(names))
    missions = list(by_mission.spacecraft.unique())
    width = .8 / len(missions)
    for i, mission in enumerate(missions):
        vals = by_mission[by_mission.spacecraft == mission].set_index("model").loc[names]
        bars = ax.bar(x + (i-(len(missions)-1)/2)*width, vals.macro_roc_auc, width, label=mission)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1), ylabel="Macro ROC-AUC",
           title="Performance by spacecraft")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "global_spacecraft_auc.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    values = [channel_results.loc[channel_results.model == name, "roc_auc"] for name in names]
    ax.boxplot(values, patch_artist=True, boxprops={"facecolor": "#c5dcef"})
    ax.set_xticks(np.arange(1, len(names)+1), names)
    ax.axhline(.5, linestyle="--", color="#777777", label="Random ranking (0.5)")
    ax.set(ylim=(0, 1), ylabel="ROC-AUC", title="Between-channel variation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "global_auc_distribution.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--benchmark-dir", type=Path, default=root / "outputs" / "benchmark")
    parser.add_argument("--annotations", type=Path, default=root / "data" / "raw" / "labeled_anomalies.csv")
    parser.add_argument("--archive", type=Path, help="Optional ZIP containing benchmarks and annotations")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "benchmark_global")
    args = parser.parse_args()
    files, labels, eligibility = read_inputs(args)
    s, e = audit(files, labels, eligibility)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    total = aggregate(s, e, ["model"])
    mission = aggregate(s, e, ["spacecraft", "model"])
    variance = aggregate(s, e, ["low_variance", "model"])
    wins = win_counts(s)
    tables = {"global_model_summary": total, "global_by_spacecraft": mission,
              "global_by_variance": variance, "global_channel_metrics": s,
              "global_events": e, "global_channel_wins": wins,
              "global_win_counts": wins.groupby(["metric", "model"], as_index=False).win_credit.sum()}
    for name, table in tables.items():
        table.to_csv(output / (name + ".csv"), index=False)
    figures(total, mission, s, output)
    overview = dict(
        channels=int(s.channel.nunique()), evaluations=len(s), models=len(MODELS),
        evaluated_samples_per_model=int(total.evaluated_samples.iloc[0]),
        anomalous_samples_per_model=int(total.anomalous_samples.iloc[0]),
        annotated_events_per_model=int(total.total_events.iloc[0]),
        partially_evaluated_events_per_model=int(total.partial_events.iloc[0]),
        channels_by_spacecraft=s[["channel", "spacecraft"]].drop_duplicates().spacecraft.value_counts().to_dict(),
        audit="PASSED",
    )
    (output / "global_overview.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")
    print("=" * 65)
    print("NASA SPACECRAFT - GLOBAL BENCHMARK")
    print("=" * 65)
    print(json.dumps(overview, indent=2))
    print("\n" + total[["model", "macro_roc_auc", "macro_average_precision", "macro_f1",
                       "macro_recall", "macro_false_positive_rate", "micro_f1",
                       "detected_events", "event_recall"]].sort_values("macro_f1", ascending=False)
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nOutputs: {output.resolve()}")


if __name__ == "__main__":
    main()
