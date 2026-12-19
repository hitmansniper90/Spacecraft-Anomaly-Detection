from pathlib import Path
import time
import random
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from dataset_autoencoder import (
    create_autoencoder_dataloaders
)

from models.lstm_autoencoder import (
    LSTMAutoencoder
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "models"
METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


CONFIG = {
    "channel": "P-1",
    "window_size": 100,
    "batch_size": 64,
    "hidden_size": 64,
    "latent_size": 32,
    "num_layers": 2,
    "dropout": 0.2,
    "learning_rate": 0.001,
    "epochs": 50,
    "patience": 10,
    "global_loss_weight": 0.5,
    "target_loss_weight": 0.5,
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


class ReconstructionLoss(nn.Module):

    def __init__(
        self,
        global_weight=0.5,
        target_weight=0.5
    ):

        super().__init__()

        self.global_weight = global_weight
        self.target_weight = target_weight

        self.mse = nn.MSELoss()

    def forward(self, reconstruction, target):

        global_loss = self.mse(
            reconstruction,
            target
        )

        target_loss = self.mse(
            reconstruction[:, :, 0],
            target[:, :, 0]
        )

        total_loss = (
            self.global_weight * global_loss
            + self.target_weight * target_loss
        )

        return (
            total_loss,
            global_loss,
            target_loss
        )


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
    total_global_loss = 0.0
    total_target_loss = 0.0

    total_samples = 0

    with torch.set_grad_enabled(training):

        for x, y in loader:

            x = x.to(
                device,
                non_blocking=True
            )

            y = y.to(
                device,
                non_blocking=True
            )

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            reconstruction = model(x)

            loss, global_loss, target_loss = (
                criterion(reconstruction, y)
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite reconstruction loss."
                )

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

            batch_size = x.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            total_global_loss += (
                global_loss.item() * batch_size
            )

            total_target_loss += (
                target_loss.item() * batch_size
            )

            total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "global_loss": (
            total_global_loss / total_samples
        ),
        "target_loss": (
            total_target_loss / total_samples
        )
    }


def plot_history(history, best_epoch, channel):

    df = pd.DataFrame(history)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 12),
        sharex=True
    )

    fig.suptitle(
        f"LSTM Autoencoder Training | {channel}",
        fontsize=16,
        fontweight="bold"
    )

    # Total reconstruction loss

    axes[0].plot(
        df["epoch"],
        df["train_loss"],
        label="Training loss"
    )

    axes[0].plot(
        df["epoch"],
        df["val_loss"],
        label="Validation loss"
    )

    axes[0].set_title(
        "Weighted Reconstruction Loss"
    )

    # Global reconstruction loss

    axes[1].plot(
        df["epoch"],
        df["train_global_loss"],
        label="Training global loss"
    )

    axes[1].plot(
        df["epoch"],
        df["val_global_loss"],
        label="Validation global loss"
    )

    axes[1].set_title(
        "Global Reconstruction Loss"
    )

    # Target reconstruction loss

    axes[2].plot(
        df["epoch"],
        df["train_target_loss"],
        label="Training target loss"
    )

    axes[2].plot(
        df["epoch"],
        df["val_target_loss"],
        label="Validation target loss"
    )

    axes[2].set_title(
        "Target Telemetry Reconstruction Loss"
    )

    axes[2].set_xlabel("Epoch")

    for ax in axes:

        ax.axvline(
            best_epoch,
            color="green",
            linestyle="--",
            label=f"Best epoch: {best_epoch}"
        )

        ax.set_ylabel("MSE Loss")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.tight_layout()

    figure_path = (
        FIGURES_DIR
        / f"{channel}_lstm_autoencoder_training.png"
    )

    fig.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    return figure_path


def train():

    set_seed(CONFIG["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("NASA SPACECRAFT - LSTM AUTOENCODER TRAINING")
    print("=" * 60)

    print("Channel:", CONFIG["channel"])
    print("Device:", device)
    print("Configuration:", CONFIG)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # Dataset preparation

    result = create_autoencoder_dataloaders(
        channel=CONFIG["channel"],
        window_size=CONFIG["window_size"],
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

    print("Input size:", result["input_size"])

    # Model initialization

    model = LSTMAutoencoder(
        input_size=result["input_size"],
        hidden_size=CONFIG["hidden_size"],
        latent_size=CONFIG["latent_size"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"]
    ).to(device)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nMODEL")
    print(model)
    print("Trainable parameters:", parameters)

    # Loss function

    criterion = ReconstructionLoss(
        global_weight=CONFIG["global_loss_weight"],
        target_weight=CONFIG["target_loss_weight"]
    )

    # Optimizer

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
        / f"{channel}_lstm_autoencoder_best.pth"
    )

    history_path = (
        METRICS_DIR
        / f"{channel}_lstm_autoencoder_history.csv"
    )

    metrics_path = (
        METRICS_DIR
        / f"{channel}_lstm_autoencoder_training.json"
    )

    # Training state

    best_val_loss = float("inf")

    best_epoch = 0
    patience_counter = 0

    best_train_metrics = None
    best_val_metrics = None

    history = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_start = time.perf_counter()

    print("\nTRAINING")

    for epoch in range(
        1,
        CONFIG["epochs"] + 1
    ):

        epoch_start = time.perf_counter()

        learning_rate = (
            optimizer.param_groups[0]["lr"]
        )

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device
        )

        train_loss = train_metrics["loss"]
        val_loss = val_metrics["loss"]

        scheduler.step(val_loss)

        improved = val_loss < best_val_loss

        if improved:

            best_val_loss = val_loss
            best_epoch = epoch

            best_train_metrics = train_metrics.copy()
            best_val_metrics = val_metrics.copy()

            patience_counter = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "config": CONFIG,
                "input_size": result["input_size"],
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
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

            "train_global_loss": (
                train_metrics["global_loss"]
            ),

            "val_global_loss": (
                val_metrics["global_loss"]
            ),

            "train_target_loss": (
                train_metrics["target_loss"]
            ),

            "val_target_loss": (
                val_metrics["target_loss"]
            ),

            "learning_rate": learning_rate,

            "epoch_time_seconds": epoch_time,

            "best_model": improved
        })

        status = (
            " | BEST MODEL"
            if improved
            else ""
        )

        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']} "
            f"| Train: {train_loss:.6f} "
            f"| Val: {val_loss:.6f} "
            f"| Val Global: "
            f"{val_metrics['global_loss']:.6f} "
            f"| Val Target: "
            f"{val_metrics['target_loss']:.6f} "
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

    # Save training metrics

    metrics = {
        "channel": channel,
        "model": "LSTM Autoencoder",
        "device": str(device),

        "trainable_parameters": parameters,

        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,

        "best_train_metrics": best_train_metrics,
        "best_validation_metrics": best_val_metrics,

        "epochs_completed": len(history),

        "training_time_seconds": training_time,

        "train_windows": len(
            result["train_dataset"]
        ),

        "validation_windows": len(
            result["val_dataset"]
        ),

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

    # Generate training curves

    figure_path = plot_history(
        history,
        best_epoch,
        channel
    )

    # Final report

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Best epoch:", best_epoch)

    print(
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    print(
        "Best validation global loss:",
        f"{best_val_metrics['global_loss']:.6f}"
    )

    print(
        "Best validation target loss:",
        f"{best_val_metrics['target_loss']:.6f}"
    )

    print("Epochs completed:", len(history))

    print(
        f"Total training time: "
        f"{training_time:.2f}s"
    )

    print("Trainable parameters:", parameters)

    print("Model saved:", model_path)
    print("History saved:", history_path)
    print("Metrics saved:", metrics_path)
    print("Figure saved:", figure_path)

    print(
        "Model size:",
        f"{model_path.stat().st_size / 1024:.2f} KB"
    )


if __name__ == "__main__":
    from cli import parse_channel
    CONFIG['channel'] = parse_channel('NASA training - train_autoencoder.py')

    train()
