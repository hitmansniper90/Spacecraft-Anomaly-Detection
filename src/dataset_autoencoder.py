import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from preprocessing import load_channel


class AutoencoderDataset(Dataset):

    def __init__(
        self,
        data,
        window_size=100,
        stride=1,
        labels=None
    ):

        if window_size < 1:
            raise ValueError("Invalid window size.")

        if stride < 1:
            raise ValueError("Invalid stride.")

        self.data = torch.as_tensor(
            data,
            dtype=torch.float32
        )

        self.window_size = window_size
        self.stride = stride

        if self.data.ndim != 2:
            raise ValueError("Expected 2D telemetry data.")

        if len(self.data) < window_size:
            raise ValueError("Insufficient data.")

        self.labels = None

        if labels is not None:

            if len(labels) != len(data):
                raise ValueError("Invalid labels length.")

            self.labels = torch.as_tensor(
                labels,
                dtype=torch.long
            )

        self.starts = np.arange(
            0,
            len(self.data) - window_size + 1,
            stride
        )

    def __len__(self):

        return len(self.starts)

    def __getitem__(self, idx):

        start = int(self.starts[idx])

        end = start + self.window_size

        # Input telemetry window
        x = self.data[start:end]

        # Reconstruction target
        y = x

        if self.labels is None:

            return x, y

        # Labels for the complete window
        window_labels = self.labels[start:end]

        # Original temporal indices
        indices = torch.arange(
            start,
            end,
            dtype=torch.long
        )

        return (
            x,
            y,
            window_labels,
            indices
        )


def create_autoencoder_dataloaders(
    channel="P-1",
    window_size=100,
    batch_size=64,
    stride=1
):

    data = load_channel(channel)

    train_dataset = AutoencoderDataset(
        data=data["train"],
        window_size=window_size,
        stride=stride
    )

    val_dataset = AutoencoderDataset(
        data=data["val"],
        window_size=window_size,
        stride=stride
    )

    test_dataset = AutoencoderDataset(
        data=data["test"],
        window_size=window_size,
        stride=stride,
        labels=data["test_labels"]
    )

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=False
    )

    return {
        "data": data,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "input_size": data["input_size"]
    }


if __name__ == "__main__":

    torch.manual_seed(42)

    CHANNEL = "P-1"
    WINDOW_SIZE = 100
    BATCH_SIZE = 64

    result = create_autoencoder_dataloaders(
        channel=CHANNEL,
        window_size=WINDOW_SIZE,
        batch_size=BATCH_SIZE
    )

    print("=" * 60)
    print("AUTOENCODER DATASET VALIDATION")
    print("=" * 60)

    print("Channel:", CHANNEL)

    print(
        "Spacecraft:",
        result["data"]["spacecraft"]
    )

    print("Input size:", result["input_size"])
    print("Window size:", WINDOW_SIZE)

    print("\nWINDOWS")

    print("Train:", len(result["train_dataset"]))
    print("Validation:", len(result["val_dataset"]))
    print("Test:", len(result["test_dataset"]))

    print("\nBATCHES")

    print("Train:", len(result["train_loader"]))
    print("Validation:", len(result["val_loader"]))
    print("Test:", len(result["test_loader"]))

    # Training batch validation

    x, y = next(
        iter(result["train_loader"])
    )

    print("\nTRAIN BATCH")

    print("X shape:", x.shape)
    print("Y shape:", y.shape)

    print("X dtype:", x.dtype)
    print("Y dtype:", y.dtype)

    print(
        "Input equals target:",
        torch.equal(x, y)
    )

    assert x.shape == (
        BATCH_SIZE,
        WINDOW_SIZE,
        result["input_size"]
    )

    assert y.shape == x.shape
    assert torch.equal(x, y)

    # Test batch validation

    x_test, y_test, labels, indices = next(
        iter(result["test_loader"])
    )

    print("\nTEST BATCH")

    print("X shape:", x_test.shape)
    print("Y shape:", y_test.shape)
    print("Labels shape:", labels.shape)
    print("Indices shape:", indices.shape)

    assert torch.equal(x_test, y_test)

    assert labels.shape == (
        BATCH_SIZE,
        WINDOW_SIZE
    )

    assert indices.shape == labels.shape

    # Temporal alignment

    print("\nTEMPORAL ALIGNMENT")

    print(
        "First window:",
        indices[0, 0].item(),
        "->",
        indices[0, -1].item()
    )

    print(
        "Second window:",
        indices[1, 0].item(),
        "->",
        indices[1, -1].item()
    )

    last_sample = result["test_dataset"][-1]

    print(
        "Last window:",
        last_sample[3][0].item(),
        "->",
        last_sample[3][-1].item()
    )

    assert indices[0].tolist() == list(
        range(WINDOW_SIZE)
    )

    np.testing.assert_allclose(
        x_test[0].numpy(),
        result["data"]["test"][:WINDOW_SIZE]
    )

    np.testing.assert_array_equal(
        labels[0].numpy(),
        result["data"]["test_labels"][:WINDOW_SIZE]
    )

    print("Temporal alignment: PASSED")

    # Anomaly label validation

    endpoint_labels = np.array([
        result["test_dataset"][i][2][-1].item()
        for i in range(len(result["test_dataset"]))
    ])

    print("\nANOMALY LABELS")

    print(
        "Total anomalous samples:",
        int(result["data"]["test_labels"].sum())
    )

    print(
        "Anomalous window endpoints:",
        int(endpoint_labels.sum())
    )

    np.testing.assert_array_equal(
        endpoint_labels,
        result["data"]["test_labels"][WINDOW_SIZE - 1:]
    )

    # GPU transfer validation

    print("\nGPU TRANSFER")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)

    print("X device:", x.device)
    print("Y device:", y.device)

    print("Finite X:", torch.isfinite(x).all().item())
    print("Finite Y:", torch.isfinite(y).all().item())

    assert torch.isfinite(x).all()
    assert torch.isfinite(y).all()

    print("\n" + "=" * 60)
    print("DATASET VALIDATION COMPLETED")
    print("=" * 60)
