
import torch
import torch.nn as nn


class LSTMMultiHorizon(nn.Module):

    def __init__(
        self,
        input_size=25,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        horizon=10
    ):
        super().__init__()

        self.horizon = horizon

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Linear(
            hidden_size,
            horizon
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        last_hidden = output[:, -1, :]

        predictions = self.fc(last_hidden)

        return predictions


if __name__ == "__main__":

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = LSTMMultiHorizon(
        input_size=25,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        horizon=10
    ).to(device)

    x = torch.randn(
        64,
        100,
        25,
        device=device
    )

    model.eval()

    with torch.inference_mode():
        y = model(x)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 60)
    print("LSTM MULTI-HORIZON MODEL VALIDATION")
    print("=" * 60)

    print(model)

    print("\nDevice:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
    print("Prediction horizon:", model.horizon)
    print("Trainable parameters:", parameters)
    print("Input dtype:", x.dtype)
    print("Output dtype:", y.dtype)
    print("Finite output:", torch.isfinite(y).all().item())

    assert y.shape == (64, 10), "Invalid output shape"
    assert torch.isfinite(y).all(), "Non-finite output"

    print("\n" + "=" * 60)
    print("MODEL VALIDATION COMPLETED")
    print("=" * 60)
