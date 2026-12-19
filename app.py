from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GLOBAL = ROOT / "outputs" / "benchmark_global"
BENCH = ROOT / "outputs" / "benchmark"
RAW = ROOT / "data" / "raw" / "test"

MODELS = {
    "LSTM V1": ("lstm", "#559cf6"),
    "LSTM V2": ("lstm_v2", "#f7b258"),
    "Isolation Forest": ("isolation_forest", "#3fc6a1"),
    "LSTM V3": ("lstm_multihorizon", "#aa91f3"),
    "LSTM Autoencoder": ("lstm_autoencoder", "#ec7790"),
}
METRICS = {
    "roc_auc": "ROC-AUC",
    "average_precision": "Average precision",
    "f1": "F1-score",
    "precision": "Precision",
    "recall": "Recall",
    "false_positive_rate": "False-positive rate",
}
COLORS = {name: colors[1] for name, colors in MODELS.items()}


def load_tables(folder=GLOBAL):
    channels = pd.read_csv(folder / "global_channel_metrics.csv")
    events = pd.read_csv(folder / "global_events.csv")
    required = {"channel", "spacecraft", "model", "evaluated_samples",
                "ground_truth_anomalies", "true_positives", "false_positives",
                "false_negatives", "true_negatives", *METRICS}
    missing = required - set(channels)
    if missing:
        raise ValueError(f"Missing metric columns: {sorted(missing)}")
    if set(channels.model) != set(MODELS) or channels.duplicated(["channel", "model"]).any():
        raise ValueError("Unexpected or duplicated channel/model pairs")
    if not channels.groupby("channel").model.nunique().eq(len(MODELS)).all():
        raise ValueError("Incomplete model comparison for at least one channel")
    return channels, events


def load_predictions(channel, selected_model, folder=BENCH):
    path = folder / f"{channel}_benchmark_predictions.csv"
    prefix = MODELS[selected_model][0]
    cols = ["sample_index", "ground_truth", prefix + "_score", prefix + "_prediction"]
    frame = pd.read_csv(path, usecols=cols).rename(
        columns={prefix + "_score": "score", prefix + "_prediction": "alert"})
    if (frame.empty or not np.all(np.diff(frame.sample_index.to_numpy()) == 1)
            or not frame.ground_truth.isin([0, 1]).all()
            or not frame.alert.isin([0, 1]).all()
            or not np.isfinite(frame.score.to_numpy()).all()):
        raise ValueError(f"Invalid prediction file: {path.name}")
    return frame


def load_telemetry(channel, index, folder=RAW):
    path = folder / f"{channel}.npy"
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=False, mmap_mode="r")
    if data.ndim != 2 or not len(index) or min(index) < 0 or max(index) >= len(data):
        raise ValueError(f"Telemetry and benchmark indices do not agree: {channel}")
    return np.asarray(data[index, 0], dtype=float)


def ratio(num, den):
    return num / den if den else 0.0


def summarize(channels, events):
    result = channels.groupby("model")[list(METRICS)].mean()
    for model, group in channels.groupby("model"):
        counts = group[["true_positives", "false_positives", "false_negatives", "true_negatives"]].sum()
        tp, fp, fn, tn = counts
        result.loc[model, "micro_f1"] = ratio(2 * tp, 2 * tp + fp + fn)
        result.loc[model, "micro_recall"] = ratio(tp, tp + fn)
        e = events[events.model == model]
        result.loc[model, "event_recall"] = ratio(e.detected.sum(), len(e))
        result.loc[model, "detected_events"] = e.detected.sum()
        result.loc[model, "total_events"] = len(e)
        result.loc[model, "event_coverage"] = e.event_coverage.mean()
    return result.reset_index()


def runs(index, mask):
    """Return exact inclusive contiguous spans where mask is true."""
    x = np.asarray(index)[np.asarray(mask, dtype=bool)]
    if not len(x):
        return []
    segments = np.split(x, np.where(np.diff(x) != 1)[0] + 1)
    return [(int(a[0]), int(a[-1])) for a in segments]


def main():
    import streamlit as st
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    st.set_page_config(page_title="Spacecraft Anomaly Detection",
                       page_icon="🛰️", layout="wide")
    st.markdown("""
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px;}
    [data-testid="stMetric"] {border:1px solid rgba(135,150,180,.28);
        border-radius:12px; padding:16px; }
    </style>
    """, unsafe_allow_html=True)

    def format_figure(fig, height=400):
        fig.update_layout(height=height, margin=dict(l=12, r=12, t=42, b=24),
                          legend_title_text="", legend_orientation="h",
                          legend=dict(yanchor="bottom", y=1.02, x=0))
        return fig

    @st.cache_data(show_spinner=False)
    def tables(channels_mtime, events_mtime):
        return load_tables()

    @st.cache_data(show_spinner=False)
    def predictions(channel, model, mtime):
        return load_predictions(channel, model)

    @st.cache_data(show_spinner=False)
    def telemetry(channel, index_tuple, mtime):
        return load_telemetry(channel, np.array(index_tuple, dtype=int))

    st.sidebar.header("Spacecraft telemetry")
    st.sidebar.caption("NASA SMAP / MSL benchmark")
    try:
        channel_file = GLOBAL / "global_channel_metrics.csv"
        event_file = GLOBAL / "global_events.csv"
        metrics, events = tables(channel_file.stat().st_mtime, event_file.stat().st_mtime)
    except (OSError, ValueError, KeyError) as exc:
        st.title("Spacecraft Anomaly Detection")
        st.error(f"Cannot load the global benchmark: {exc}")
        st.code("python src/benchmark_global.py", language="powershell")
        st.stop()

    mission = st.sidebar.selectbox("Mission", ["All missions", *sorted(metrics.spacecraft.unique())])
    selected = metrics if mission == "All missions" else metrics[metrics.spacecraft == mission]
    channel_info = selected.drop_duplicates("channel")
    valid_channels = sorted(channel_info.channel)
    event_subset = events[events.channel.isin(valid_channels)]
    if not valid_channels:
        st.warning("No evaluated channels match the selected mission.")
        st.stop()
    page = st.sidebar.radio("View", ["Overview", "Channel explorer", "Event analysis"])
    st.sidebar.divider()
    st.sidebar.caption("Offline benchmark · no live mission connection")
    st.sidebar.caption("Scores and decisions use the saved benchmark outputs.")

    st.title("Spacecraft Anomaly Detection")
    st.caption(f"NASA telemetry benchmark  /  {mission}  /  {len(valid_channels)} evaluated channels")

    if page == "Overview":
        overview = summarize(selected, event_subset)
        one_model = channel_info
        events_count = int(event_subset[event_subset.model == list(MODELS)[0]].shape[0])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Channels", f"{len(valid_channels):,}")
        k2.metric("Model evaluations", f"{len(selected):,}")
        k3.metric("Test samples per method", f"{int(one_model.evaluated_samples.sum()):,}")
        k4.metric("Annotated events", f"{events_count:,}")
        st.subheader("Model comparison")
        metric = st.selectbox("Ranking metric", list(METRICS), format_func=METRICS.get)
        sorted_data = overview.sort_values(metric, ascending=(metric == "false_positive_rate"))
        left, right = st.columns(2)
        with left:
            chart = px.bar(sorted_data, x=metric, y="model", color="model",
                           color_discrete_map=COLORS, orientation="h", text_auto=".3f",
                           labels={metric: METRICS[metric], "model": "Method"})
            chart.update_yaxes(autorange="reversed")
            chart.update_xaxes(range=[0, 1.05])
            chart.update_traces(textposition="outside", cliponaxis=False)
            chart.update_layout(showlegend=False)
            st.plotly_chart(format_figure(chart), use_container_width=True)
        with right:
            chart = px.scatter(overview, x="false_positive_rate", y="recall", color="model",
                               color_discrete_map=COLORS, hover_name="model",
                               labels={"false_positive_rate": "Macro false-positive rate",
                                       "recall": "Macro recall"})
            chart.update_traces(marker=dict(size=14))
            chart.update_xaxes(range=[0, 1])
            chart.update_yaxes(range=[0, 1])
            st.plotly_chart(format_figure(chart), use_container_width=True)
        st.caption("Macro metrics weight each channel equally. An ideal detector lies in the upper-left of the trade-off chart.")
        st.subheader("Performance across channels")
        dist = px.box(selected, x="model", y=metric, color="model",
                      color_discrete_map=COLORS, points="outliers",
                      labels={metric: METRICS[metric], "model": ""})
        if metric == "roc_auc":
            dist.add_hline(y=.5, line_dash="dash", annotation_text="Random ranking")
        dist.update_layout(showlegend=False)
        dist.update_yaxes(range=[0, 1])
        st.plotly_chart(format_figure(dist), use_container_width=True)
        st.subheader("Channel-level comparison")
        matrix = selected.pivot(index="channel", columns="model", values=metric).reindex(columns=list(MODELS))
        fig = px.imshow(matrix, zmin=0, zmax=1, color_continuous_scale="Viridis",
                        labels=dict(x="Model", y="Channel", color=METRICS[metric]),
                        aspect="auto")
        st.plotly_chart(format_figure(fig, height=max(450, 18*len(matrix))), use_container_width=True)
        display = sorted_data.copy()
        display["detected_events"] = display.detected_events.astype(int)
        display["total_events"] = display.total_events.astype(int)
        st.dataframe(display.round(4), hide_index=True, use_container_width=True)
        st.download_button("Download filtered summary CSV", display.to_csv(index=False),
                           file_name="filtered_model_summary.csv", mime="text/csv")

    elif page == "Channel explorer":
        c1, c2 = st.columns([1, 2])
        channel = c1.selectbox("Channel", valid_channels, index=valid_channels.index("P-1") if "P-1" in valid_channels else 0)
        model = c2.selectbox("Detector", list(MODELS), index=4)
        row = selected[(selected.channel == channel) & (selected.model == model)].iloc[0]
        a, b, c, d = st.columns(4)
        a.metric("ROC-AUC", f"{row.roc_auc:.3f}")
        b.metric("F1-score", f"{row.f1:.3f}")
        c.metric("Recall", f"{row.recall:.1%}")
        d.metric("False-positive rate", f"{row.false_positive_rate:.1%}")
        st.caption(f"{row.spacecraft} · {int(row.evaluated_samples):,} aligned test samples")
        try:
            path = BENCH / f"{channel}_benchmark_predictions.csv"
            pred = predictions(channel, model, path.stat().st_mtime)
        except (OSError, ValueError, KeyError) as exc:
            st.warning(f"Prediction timeline unavailable: {exc}")
            pred = None
        if pred is not None:
            start, end = int(pred.sample_index.iloc[0]), int(pred.sample_index.iloc[-1])
            bounds = st.slider("Sample interval", min_value=start, max_value=end,
                               value=(start, end), key=f"interval-{channel}")
            subset = pred[pred.sample_index.between(*bounds)]
            x = subset.sample_index.to_numpy()
            raw_path = RAW / f"{channel}.npy"
            raw_values = None
            if raw_path.is_file():
                try:
                    raw_values = telemetry(channel, tuple(x), raw_path.stat().st_mtime)
                except (OSError, ValueError, IndexError) as exc:
                    st.warning(f"Raw telemetry unavailable: {exc}")
            else:
                st.info("Raw telemetry is not installed. Saved anomaly scores and labels remain available.")
            has_raw = raw_values is not None
            nr = 2 if has_raw else 1
            fig = make_subplots(rows=nr, cols=1, shared_xaxes=True,
                                vertical_spacing=.09,
                                subplot_titles=("Telemetry (stored target feature)", "Anomaly score") if has_raw else ("Anomaly score",))
            if has_raw:
                fig.add_trace(go.Scattergl(x=x, y=raw_values, mode="lines", name="Telemetry",
                                          line=dict(color="#559cf6", width=1.3)), row=1, col=1)
            fig.add_trace(go.Scattergl(x=x, y=subset.score, mode="lines", name="Score",
                                      line=dict(color="#aa91f3", width=1.3)), row=nr, col=1)
            flagged = subset[subset.alert == 1]
            fig.add_trace(go.Scattergl(x=flagged.sample_index, y=flagged.score, mode="markers",
                                      name="Predicted alert", marker=dict(color="#f7b258", size=5, opacity=.7)), row=nr, col=1)
            spans = runs(x, subset.ground_truth)
            for start_event, end_event in spans:
                fig.add_vrect(x0=start_event-.5, x1=end_event+.5, fillcolor="#ec7790",
                              opacity=.18, line_width=0, row="all", col=1)
            fig.update_xaxes(title_text="Test sample index", row=nr, col=1)
            st.plotly_chart(format_figure(fig, 650 if has_raw else 390), use_container_width=True)
            st.caption("Pink shading = annotated anomaly interval; orange markers = saved alerts. No threshold is fitted to test labels.")
        st.subheader("Confusion matrix")
        values = [[int(row.true_negatives), int(row.false_positives)],
                  [int(row.false_negatives), int(row.true_positives)]]
        fig = px.imshow(values, text_auto=True, x=["Normal", "Anomaly"], y=["Normal", "Anomaly"],
                        labels=dict(x="Predicted", y="Actual", color="Samples"), color_continuous_scale="Blues")
        st.plotly_chart(format_figure(fig, 360), use_container_width=True)
        st.subheader("Comparison on the selected channel")
        table = selected[selected.channel == channel][["model", *METRICS, "event_recall", "mean_event_coverage"]]
        st.dataframe(table.round(4), hide_index=True, use_container_width=True)
        st.subheader("Annotated events")
        e = event_subset[(event_subset.channel == channel) & (event_subset.model == model)]
        st.dataframe(e[["start", "end", "detected", "event_coverage", "delay_samples",
                         "alarm_active_before_event"]], hide_index=True, use_container_width=True)

    else:
        st.subheader("Event detection")
        overview = summarize(selected, event_subset)
        fig = px.bar(overview, x="model", y="event_recall", color="model",
                     color_discrete_map=COLORS, text_auto=".1%",
                     hover_data=["detected_events", "total_events"],
                     labels={"event_recall": "Detected event fraction", "model": ""})
        fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
        fig.update_layout(showlegend=False)
        st.plotly_chart(format_figure(fig), use_container_width=True)
        st.caption("An event is detected if at least one saved alert falls within its evaluated interval; this does not imply full coverage or a new alert.")
        selected_model = st.selectbox("Detector", list(MODELS))
        status = st.radio("Event status", ["All", "Detected", "Missed"], horizontal=True)
        data = event_subset[event_subset.model == selected_model]
        if status != "All":
            data = data[data.detected == (status == "Detected")]
        st.dataframe(data[["spacecraft", "channel", "start", "end", "event_length",
                            "evaluated_event_samples", "detected", "event_coverage",
                            "delay_samples", "alarm_active_before_event"]],
                     hide_index=True, use_container_width=True)
        st.download_button("Download events CSV", data.to_csv(index=False),
                           file_name="filtered_events.csv", mime="text/csv")


if __name__ == "__main__":
    main()
