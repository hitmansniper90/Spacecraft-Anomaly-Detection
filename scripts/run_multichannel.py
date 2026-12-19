
import argparse
import json
import os
import subprocess
import sys
import time
import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT = ROOT / "outputs"

MODELS = OUTPUT / "models"
METRICS = OUTPUT / "metrics"
BENCHMARK = OUTPUT / "benchmark"

AUDIT_PATH = BENCHMARK / "channel_eligibility.csv"

RUN_DIR = OUTPUT / "multichannel"
LOG_DIR = RUN_DIR / "logs"
STATE_PATH = RUN_DIR / "progress.json"
REPORT_PATH = RUN_DIR / "execution_report.csv"

STEPS = [
    (
        "train_isolation_forest.py",
        MODELS,
        "isolation_forest.joblib"
    ),
    (
        "train.py",
        MODELS,
        "lstm_best.pth"
    ),
    (
        "train_multihorizon.py",
        MODELS,
        "lstm_multihorizon_best.pth"
    ),
    (
        "train_autoencoder.py",
        MODELS,
        "lstm_autoencoder_best.pth"
    ),
    (
        "evaluate_isolation_forest.py",
        METRICS,
        "isolation_forest_predictions.csv"
    ),
    (
        "evaluate.py",
        METRICS,
        "lstm_predictions.csv"
    ),
    (
        "evaluate_v2.py",
        METRICS,
        "lstm_v2_predictions.csv"
    ),
    (
        "evaluate_multihorizon.py",
        METRICS,
        "lstm_multihorizon_predictions.csv"
    ),
    (
        "evaluate_autoencoder.py",
        METRICS,
        "lstm_autoencoder_predictions.csv"
    ),
    (
        "benchmark.py",
        BENCHMARK,
        "benchmark_summary.csv"
    )
]


def timestamp():
    return datetime.now().isoformat(
        timespec="seconds"
    )


def parse_args():

    parser = argparse.ArgumentParser(
        description="NASA multichannel experiments"
    )

    parser.add_argument(
        "--channels",
        nargs="+",
        default=None
    )

    parser.add_argument(
        "--spacecraft",
        choices=["ALL", "SMAP", "MSL"],
        default="ALL"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--force",
        action="store_true"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    parser.add_argument(
        "--stop-on-error",
        action="store_true"
    )

    return parser.parse_args()


def select_channels(args):

    if not AUDIT_PATH.exists():
        raise FileNotFoundError(
            "Run scripts/audit_multichannel.py first."
        )

    df = pd.read_csv(AUDIT_PATH)

    eligible = (
        df["eligible"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    df = df[eligible].copy()

    if args.spacecraft != "ALL":
        df = df[
            df["spacecraft"] == args.spacecraft
        ]

    if args.channels:

        available = set(df["channel"])
        invalid = set(args.channels) - available

        if invalid:
            raise ValueError(
                f"Ineligible channels: {sorted(invalid)}"
            )

        df = df[
            df["channel"].isin(args.channels)
        ]

    df = df.sort_values("channel")

    if args.limit is not None:

        if args.limit <= 0:
            raise ValueError(
                "--limit must be positive."
            )

        df = df.head(args.limit)

    if df.empty:
        raise ValueError("No channels selected.")

    return df


def load_state():

    if not STATE_PATH.exists():
        return {}

    with STATE_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


def save_state(state):

    temporary = STATE_PATH.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            state,
            f,
            indent=4,
            ensure_ascii=False
        )

    os.replace(temporary, STATE_PATH)


def save_report(state):

    rows = []

    for channel, steps in state.items():

        for step, result in steps.items():

            rows.append({
                "channel": channel,
                "step": step,
                **result
            })

    temporary = REPORT_PATH.with_suffix(".tmp")

    pd.DataFrame(rows).to_csv(
        temporary,
        index=False
    )

    os.replace(temporary, REPORT_PATH)


def fingerprint(channel):

    digest = hashlib.sha256()

    files = sorted(SRC.rglob("*.py"))

    files += [
        ROOT / "data/raw/labeled_anomalies.csv",
        ROOT / "data/raw/train" / f"{channel}.npy",
        ROOT / "data/raw/test" / f"{channel}.npy"
    ]

    for path in files:

        digest.update(
            str(path.relative_to(ROOT)).encode()
        )

        digest.update(path.read_bytes())

    return digest.hexdigest()


def artifact_valid(path):

    return (
        path.is_file()
        and path.stat().st_size > 0
    )


def run_step(
    channel,
    script,
    directory,
    suffix,
    state,
    signature,
    force=False
):

    expected = directory / f"{channel}_{suffix}"

    channel_state = state.setdefault(channel, {})

    previous = channel_state.get(script, {})

    if (
        not force
        and previous.get("status") == "SUCCESS"
        and previous.get("fingerprint") == signature
        and artifact_valid(expected)
    ):

        print(f"  SKIP | {script}")
        return True, False

    log_path = (
        LOG_DIR /
        f"{channel}_{Path(script).stem}.log"
    )

    command = [
        sys.executable,
        "-u",
        str(SRC / script),
        "--channel",
        channel
    ]

    print(f"  RUN  | {script}", flush=True)

    started = time.perf_counter()

    channel_state[script] = {
        "status": "RUNNING",
        "started_at": timestamp(),
        "fingerprint": signature,
        "log": str(log_path.relative_to(ROOT))
    }

    save_state(state)

    # Prevent an old artifact from being
    # mistaken for a newly generated result.
    if expected.exists():
        expected.unlink()

    try:

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUTF8"] = "1"

        with log_path.open(
            "w",
            encoding="utf-8"
        ) as log:

            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                check=False
            )

        duration = time.perf_counter() - started

        success = (
            result.returncode == 0
            and artifact_valid(expected)
        )

        channel_state[script].update({
            "status": (
                "SUCCESS" if success else "FAILED"
            ),
            "duration_seconds": round(duration, 3),
            "return_code": result.returncode,
            "finished_at": timestamp(),
            "artifact": str(
                expected.relative_to(ROOT)
            )
        })

        if success:

            print(
                f"  OK   | {script} "
                f"({duration:.2f}s)"
            )

        else:

            print(f"  FAIL | {script}")
            print(f"  Log: {log_path}")

    except KeyboardInterrupt:

        channel_state[script].update({
            "status": "INTERRUPTED",
            "finished_at": timestamp()
        })

        save_state(state)
        save_report(state)

        raise

    except Exception as exc:

        success = False

        channel_state[script].update({
            "status": "FAILED",
            "error": str(exc),
            "finished_at": timestamp()
        })

        print(f"  ERROR | {exc}")

    save_state(state)
    save_report(state)

    return success, True


def run_channel(channel, state, force):

    signature = fingerprint(channel)

    upstream_changed = force

    for index, (script, directory, suffix) in enumerate(
        STEPS
    ):

        previous = state.get(
            channel, {}
        ).get(script, {})

        expected = directory / f"{channel}_{suffix}"

        must_run = (
            upstream_changed
            or previous.get("status") != "SUCCESS"
            or previous.get("fingerprint") != signature
            or not artifact_valid(expected)
        )

        if must_run:

            # Invalidate downstream steps before
            # executing an upstream dependency.
            channel_state = state.setdefault(
                channel, {}
            )

            for later_script, _, _ in STEPS[index + 1:]:

                channel_state.pop(
                    later_script,
                    None
                )

            save_state(state)

        success, executed = run_step(
            channel=channel,
            script=script,
            directory=directory,
            suffix=suffix,
            state=state,
            signature=signature,
            force=must_run
        )

        if not success:
            return False

        upstream_changed = (
            upstream_changed or executed
        )

    return True


def main():

    args = parse_args()

    channels = select_channels(args)

    print("=" * 65)
    print("NASA MULTICHANNEL EXPERIMENT RUNNER")
    print("=" * 65)

    print("Selected channels:", len(channels))
    print("Training steps:", len(channels) * 4)
    print("Evaluation steps:", len(channels) * 5)
    print("Benchmarks:", len(channels))

    print("\nCHANNELS")
    print(
        channels[[
            "channel",
            "spacecraft",
            "features"
        ]].to_string(index=False)
    )

    if args.dry_run:

        print("\nDRY RUN - No experiments executed.")
        return 0

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    state = load_state()

    successful = []
    failed = []

    start = time.perf_counter()

    try:

        for i, row in enumerate(
            channels.itertuples(index=False),
            start=1
        ):

            channel = row.channel

            print("\n" + "=" * 65)

            print(
                f"[{i}/{len(channels)}] "
                f"{channel} | {row.spacecraft}"
            )

            print("=" * 65)

            success = run_channel(
                channel,
                state,
                args.force
            )

            if success:

                successful.append(channel)
                print("CHANNEL COMPLETED")

            else:

                failed.append(channel)
                print("CHANNEL FAILED")

                if args.stop_on_error:
                    break

    except KeyboardInterrupt:

        print("\nCampaign interrupted.")
        print("Progress saved.")
        print("Run the same command to resume.")

        save_state(state)
        save_report(state)

        return 130

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 65)
    print("CAMPAIGN SUMMARY")
    print("=" * 65)

    print("Selected:", len(channels))
    print("Successful:", len(successful))
    print("Failed:", len(failed))

    print(
        "Not attempted:",
        len(channels) - len(successful) - len(failed)
    )

    print("Failed channels:", failed)
    print(f"Elapsed time: {elapsed / 60:.2f} min")

    print("Progress:", STATE_PATH)
    print("Report:", REPORT_PATH)
    print("Logs:", LOG_DIR)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
