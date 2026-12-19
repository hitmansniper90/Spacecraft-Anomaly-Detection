import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"


def audit_channels():

    labels = pd.read_csv(
        DATA_DIR / "labeled_anomalies.csv"
    )

    counts = labels["chan_id"].value_counts()

    annotated = set(counts.index)

    duplicated = set(
        counts[counts > 1].index
    )

    train_channels = {
        p.stem
        for p in (DATA_DIR / "train").glob("*.npy")
    }

    test_channels = {
        p.stem
        for p in (DATA_DIR / "test").glob("*.npy")
    }

    available = (
        annotated
        & train_channels
        & test_channels
    ) - duplicated

    return {
        "annotation_rows": len(labels),
        "unique_annotations": len(annotated),
        "train_files": len(train_channels),
        "test_files": len(test_channels),
        "duplicated_channels": sorted(duplicated),
        "unlabeled_train": sorted(
            train_channels - annotated
        ),
        "unlabeled_test": sorted(
            test_channels - annotated
        ),
        "missing_train": sorted(
            annotated - train_channels
        ),
        "missing_test": sorted(
            annotated - test_channels
        ),
        "available_channels": sorted(available)
    }


def get_available_channels():

    return audit_channels()["available_channels"]


def parse_channel(description=None):

    parser = argparse.ArgumentParser(
        description=description
    )

    parser.add_argument(
        "--channel",
        type=str,
        default="P-1",
        choices=get_available_channels(),
        help="NASA telemetry channel (default: P-1)"
    )

    args = parser.parse_args()

    return args.channel


if __name__ == "__main__":

    channel = parse_channel(
        "NASA Spacecraft Channel CLI Validation"
    )

    audit = audit_channels()

    print("=" * 60)
    print("NASA DATASET INTEGRITY AUDIT")
    print("=" * 60)

    print(
        "Annotation rows:",
        audit["annotation_rows"]
    )

    print(
        "Unique annotations:",
        audit["unique_annotations"]
    )

    print("Train files:", audit["train_files"])
    print("Test files:", audit["test_files"])

    print("\nDATASET ISSUES")

    print(
        "Duplicated channels:",
        audit["duplicated_channels"]
    )

    print(
        "Unlabeled train:",
        audit["unlabeled_train"]
    )

    print(
        "Unlabeled test:",
        audit["unlabeled_test"]
    )

    print(
        "Missing train:",
        audit["missing_train"]
    )

    print(
        "Missing test:",
        audit["missing_test"]
    )

    print("\nCHANNEL VALIDATION")

    print(
        "Available channels:",
        len(audit["available_channels"])
    )

    print("Selected channel:", channel)
    print("Train file: OK")
    print("Test file: OK")

    print("=" * 60)
    print("CLI VALIDATION COMPLETED")
    print("=" * 60)