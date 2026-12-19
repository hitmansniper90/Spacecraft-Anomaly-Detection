import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from preprocessing import load_channel


class TelemetryDataset(Dataset):

    def __init__(
        self,
        data,
        window_size=100,
        horizon=1,
        stride=1,
        labels=None
    ):

        if data.ndim != 2:
            raise ValueError("Data must be a 2D array.")

        if window_size < 1 or horizon < 1 or stride < 1:
            raise ValueError("Invalid window parameters.")

        if len(data) < window_size + horizon:
            raise ValueError("Insufficient data.")

        self.data = torch.as_tensor(
            data, dtype=torch.float32
        )

        self.window_size = window_size
        self.horizon = horizon
        self.stride = stride

        self.labels = None

        if labels is not None:

            if len(labels) != len(data):
                raise ValueError("Label length mismatch.")

            self.labels = torch.as_tensor(
                labels, dtype=torch.long
            )

        self.num_windows = (
            (len(data) - window_size - horizon)
            // stride
        ) + 1

    def __len__(self):

        return self.num_windows

    def __getitem__(self, index):

        start = index * self.stride
        end = start + self.window_size

        target_idx = end + self.horizon - 1

        # Historical telemetry and command features
        x = self.data[start:end]

        # Predict only the telemetry target
        y = self.data[target_idx, 0].reshape(1)

        if self.labels is not None:

            return x, y, self.labels[target_idx], target_idx

        return x, y


def create_dataloaders(
    channel="P-1",
    window_size=100,
    batch_size=64,
    horizon=1,
    stride=1
):

    data = load_channel(channel)

    train_dataset = TelemetryDataset(
        data["train"],
        window_size=window_size,
        horizon=horizon,
        stride=stride
    )

    val_dataset = TelemetryDataset(
        data["val"],
        window_size=window_size,
        horizon=horizon,
        stride=stride
    )

    test_dataset = TelemetryDataset(
        data["test"],
        window_size=window_size,
        horizon=horizon,
        stride=stride,
        labels=data["test_labels"]
    )

    use_cuda = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "input_size": data["input_size"],
        "scaler": data["scaler"],
        "spacecraft": data["spacecraft"],
        "channel": channel
    }


if __name__ == "__main__":

    loaders = create_dataloaders()

    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]
    test_loader = loaders["test_loader"]

    print("=" * 50)
    print("PYTORCH DATASET VALIDATION")
    print("=" * 50)

    print("Channel:", loaders["channel"])
    print("Spacecraft:", loaders["spacecraft"])
    print("Input size:", loaders["input_size"])

    print("\nWINDOWS")
    print("Train:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))

    print("\nBATCHES")
    print("Train:", len(train_loader))
    print("Validation:", len(val_loader))
    print("Test:", len(test_loader))

    x, y = next(iter(train_loader))

    print("\nTRAIN BATCH")
    print("X shape:", x.shape)
    print("Y shape:", y.shape)
    print("X dtype:", x.dtype)
    print("Y dtype:", y.dtype)

    x, y, labels, indices = next(iter(test_loader))

    print("\nTEST BATCH")
    print("X shape:", x.shape)
    print("Y shape:", y.shape)
    print("Labels shape:", labels.shape)
    print("Indices shape:", indices.shape)
    print("First target index:", indices[0].item())

    if torch.cuda.is_available():

        x = x.to("cuda")
        y = y.to("cuda")

        print("\nGPU TRANSFER")
        print("X device:", x.device)
        print("Y device:", y.device)

    print("\nDataset validation completed.")
