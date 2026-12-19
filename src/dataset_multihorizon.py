import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from preprocessing import load_channel


class MultiHorizonDataset(Dataset):

    def __init__(
        self,
        data,
        window_size=100,
        horizon=10,
        stride=1,
        labels=None
    ):

        if window_size < 1:
            raise ValueError("Invalid window size.")

        if horizon < 1:
            raise ValueError("Invalid prediction horizon.")

        if stride < 1:
            raise ValueError("Invalid stride.")

        self.data = torch.as_tensor(
            data,
            dtype=torch.float32
        )

        self.window_size = window_size
        self.horizon = horizon
        self.stride = stride

        self.labels = None

        if labels is not None:

            if len(labels) != len(data):
                raise ValueError("Invalid labels length.")

            self.labels = torch.as_tensor(
                labels,
                dtype=torch.long
            )

        if len(self.data) < window_size + horizon:
            raise ValueError("Insufficient data.")

        self.starts = np.arange(
            0,
            len(self.data) - window_size - horizon + 1,
            stride
        )

    def __len__(self):

        return len(self.starts)

    def __getitem__(self, idx):

        start = int(self.starts[idx])

        input_end = start + self.window_size

        target_end = input_end + self.horizon

        # Historical observations
        x = self.data[start:input_end]

        # Future target telemetry
        y = self.data[
            input_end:target_end,
            0
        ]

        if self.labels is None:
            return x, y

        target_labels = self.labels[
            input_end:target_end
        ]

        target_indices = torch.arange(
            input_end,
            target_end,
            dtype=torch.long
        )

        return (
            x,
            y,
            target_labels,
            target_indices
        )


def create_multihorizon_dataloaders(
    channel="P-1",
    window_size=100,
    horizon=10,
    batch_size=64,
    stride=1
):

    data = load_channel(channel)

    train_dataset = MultiHorizonDataset(
        data=data["train"],
        window_size=window_size,
        horizon=horizon,
        stride=stride
    )

    val_dataset = MultiHorizonDataset(
        data=data["val"],
        window_size=window_size,
        horizon=horizon,
        stride=stride
    )

    test_dataset = MultiHorizonDataset(
        data=data["test"],
        window_size=window_size,
        horizon=horizon,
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

    WINDOW_SIZE = 100
    HORIZON = 10
    BATCH_SIZE = 64

    result = create_multihorizon_dataloaders(
        channel="P-1",
        window_size=WINDOW_SIZE,
        horizon=HORIZON,
        batch_size=BATCH_SIZE
    )

    print("=" * 60)
    print("MULTI-HORIZON DATASET VALIDATION")
    print("=" * 60)

    print("Channel:", result["data"]["channel"])
    print("Spacecraft:", result["data"]["spacecraft"])
    print("Input size:", result["input_size"])
    print("Window size:", WINDOW_SIZE)
    print("Prediction horizon:", HORIZON)

    print("\nWINDOWS")

    print("Train:", len(result["train_dataset"]))
    print("Validation:", len(result["val_dataset"]))
    print("Test:", len(result["test_dataset"]))

    print("\nBATCHES")

    print("Train:", len(result["train_loader"]))
    print("Validation:", len(result["val_loader"]))
    print("Test:", len(result["test_loader"]))

    x, y = next(iter(result["train_loader"]))

    print("\nTRAIN BATCH")

    print("X shape:", x.shape)
    print("Y shape:", y.shape)
    print("X dtype:", x.dtype)
    print("Y dtype:", y.dtype)

    x_test, y_test, labels, indices = next(
        iter(result["test_loader"])
    )

    print("\nTEST BATCH")

    print("X shape:", x_test.shape)
    print("Y shape:", y_test.shape)
    print("Labels shape:", labels.shape)
    print("Indices shape:", indices.shape)

    print("\nTEMPORAL ALIGNMENT")

    print("First target indices:", indices[0].tolist())
    print("Second target indices:", indices[1].tolist())

    last_sample = result["test_dataset"][-1]

    print(
        "Last target indices:",
        last_sample[3].tolist()
    )

    assert x.shape == (
        BATCH_SIZE,
        WINDOW_SIZE,
        result["input_size"]
    )

    assert y.shape == (
        BATCH_SIZE,
        HORIZON
    )

    assert indices[0].tolist() == list(
        range(
            WINDOW_SIZE,
            WINDOW_SIZE + HORIZON
        )
    )

    # Verify target values and label alignment
    raw_test = result["data"]["test"]

    np.testing.assert_allclose(
        y_test[0].numpy(),
        raw_test[100:110, 0]
    )

    np.testing.assert_array_equal(
        labels[0].numpy(),
        result["data"]["test_labels"][100:110]
    )

    print("Temporal alignment: PASSED")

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

    print("\n" + "=" * 60)
    print("DATASET VALIDATION COMPLETED")
    print("=" * 60)
