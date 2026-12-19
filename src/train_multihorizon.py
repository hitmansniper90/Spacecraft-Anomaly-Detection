from pathlib import Path
import time
import random
import json

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from dataset_multihorizon import (
    create_multihorizon_dataloaders
)

from models.lstm_multihorizon import (
    LSTMMultiHorizon
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "models"
METRICS_DIR = ROOT / "outputs" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


CONFIG = {
    "channel": "P-1",
    "window_size": 100,
    "horizon": 10,
    "batch_size": 64,
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "learning_rate": 0.001,
    "epochs": 50,
    "patience": 10,
    "seed": 42
}


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for x, y in loader:

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(x)

        loss = criterion(predictions, y)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_samples += x.size(0)

    return total_loss / total_samples


def validate_epoch(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():

        for x, y in loader:

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            predictions = model(x)

            loss = criterion(predictions, y)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite validation loss."
                )

            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)

    return total_loss / total_samples


def train():

    set_seed(CONFIG["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("NASA SPACECRAFT - LSTM MULTI-HORIZON TRAINING")
    print("=" * 60)

    print("Channel:", CONFIG["channel"])
    print("Device:", device)
    print("Configuration:", CONFIG)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # Prepare datasets

    result = create_multihorizon_dataloaders(
        channel=CONFIG["channel"],
        window_size=CONFIG["window_size"],
        horizon=CONFIG["horizon"],
        batch_size=CONFIG["batch_size"]
    )

    train_loader = result["train_loader"]
    val_loader = result["val_loader"]

    print("\nDATASET")

    print(
        "Train windows:",
        len(result["train_dataset"])
    )

    print(
        "Validation windows:",
        len(result["val_dataset"])
    )

    print(
        "Input size:",
        result["input_size"]
    )

    # Initialize model

    model = LSTMMultiHorizon(
        input_size=result["input_size"],
        hidden_size=CONFIG["hidden_size"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"],
        horizon=CONFIG["horizon"]
    ).to(device)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nMODEL")
    print(model)
    print("Trainable parameters:", parameters)

    # Loss and optimizer

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CONFIG["learning_rate"]
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-6
        )
    )

    # Output paths

    channel = CONFIG["channel"]

    model_path = (
        MODEL_DIR
        / f"{channel}_lstm_multihorizon_best.pth"
    )

    history_path = (
        METRICS_DIR
        / f"{channel}_lstm_multihorizon_history.csv"
    )

    metrics_path = (
        METRICS_DIR
        / f"{channel}_lstm_multihorizon_training.json"
    )

    # Training state

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    history = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_start = time.perf_counter()

    print("\nTRAINING")

    for epoch in range(1, CONFIG["epochs"] + 1):

        epoch_start = time.perf_counter()

        learning_rate = optimizer.param_groups[0]["lr"]

        train_loss = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss = validate_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_loss)

        improved = val_loss < best_val_loss

        if improved:

            best_val_loss = val_loss
            best_epoch = epoch

            patience_counter = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "config": CONFIG,
                "input_size": result["input_size"],
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "scaler_mean": (
                    result["data"]["scaler"]
                    .mean_.tolist()
                ),
                "scaler_scale": (
                    result["data"]["scaler"]
                    .scale_.tolist()
                )
            }

            torch.save(
                checkpoint,
                model_path
            )

        else:

            patience_counter += 1

        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": learning_rate,
            "epoch_time_seconds": epoch_time,
            "best_model": improved
        })

        status = " | BEST MODEL" if improved else ""

        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']} "
            f"| Train: {train_loss:.6f} "
            f"| Val: {val_loss:.6f} "
            f"| LR: {learning_rate:.2e} "
            f"| Time: {epoch_time:.2f}s"
            f"{status}"
        )

        if patience_counter >= CONFIG["patience"]:

            print("\nEarly stopping triggered.")

            break

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_time = (
        time.perf_counter() - training_start
    )

    # Save training history

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    metrics = {
        "channel": channel,
        "model": "LSTM V3 Multi-Horizon",
        "device": str(device),
        "trainable_parameters": parameters,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "epochs_completed": len(history),
        "training_time_seconds": training_time,
        "train_windows": len(result["train_dataset"]),
        "validation_windows": len(result["val_dataset"]),
        "config": CONFIG
    }

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Best epoch:", best_epoch)

    print(
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    print("Epochs completed:", len(history))

    print(
        f"Total training time: "
        f"{training_time:.2f}s"
    )

    print(
        "Trainable parameters:",
        parameters
    )

    print("Model saved:", model_path)
    print("History saved:", history_path)
    print("Metrics saved:", metrics_path)

    print(
        "Model size:",
        f"{model_path.stat().st_size / 1024:.2f} KB"
    )


if __name__ == "__main__":
    from cli import parse_channel
    CONFIG['channel'] = parse_channel('NASA training - train_multihorizon.py')

    train()
