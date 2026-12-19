from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from dataset import create_dataloaders
from models.lstm import LSTMPredictor


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "models"
METRICS_DIR = ROOT / "outputs" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


CONFIG = {
    "channel": "P-1",
    "window_size": 100,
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


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):

        for x, y in loader:

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            prediction = model(x)

            loss = criterion(prediction, y)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss detected.")

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)

    return total_loss / total_samples


def train():

    set_seed(CONFIG["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    loaders = create_dataloaders(
        channel=CONFIG["channel"],
        window_size=CONFIG["window_size"],
        batch_size=CONFIG["batch_size"]
    )

    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]

    model = LSTMPredictor(
        input_size=loaders["input_size"],
        hidden_size=CONFIG["hidden_size"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"]
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CONFIG["learning_rate"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    channel = CONFIG["channel"]

    model_path = MODEL_DIR / f"{channel}_lstm_best.pth"

    print("=" * 60)
    print("NASA SPACECRAFT - LSTM TRAINING")
    print("=" * 60)

    print("Channel:", channel)
    print("Device:", device)
    print("Configuration:", CONFIG)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    start_time = time.perf_counter()

    for epoch in range(1, CONFIG["epochs"] + 1):

        epoch_start = time.perf_counter()

        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_loss = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_loss)

        lr = optimizer.param_groups[0]["lr"]

        duration = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": lr,
            "duration_seconds": duration
        })

        improved = val_loss < best_val_loss

        if improved:

            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_loss": val_loss,
                "config": CONFIG,
                "input_size": loaders["input_size"],
                "scaler_mean": loaders["scaler"].mean_.tolist(),
                "scaler_scale": loaders["scaler"].scale_.tolist()
            }, model_path)

        else:
            patience_counter += 1

        marker = " | BEST MODEL" if improved else ""

        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"LR: {lr:.2e} | "
            f"Time: {duration:.2f}s"
            f"{marker}"
        )

        if patience_counter >= CONFIG["patience"]:

            print("\nEarly stopping triggered.")
            break

    history_path = (
        METRICS_DIR / f"{channel}_lstm_history.csv"
    )

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    total_time = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Total training time: {total_time:.2f}s")
    print("Model saved:", model_path)
    print("History saved:", history_path)


if __name__ == "__main__":
    from cli import parse_channel
    CONFIG['channel'] = parse_channel('NASA training - train.py')

    train()
