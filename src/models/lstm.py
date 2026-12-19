
import torch
import torch.nn as nn


class LSTMPredictor(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Linear(
            hidden_size,
            1
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        last_output = output[:, -1, :]

        prediction = self.fc(last_output)

        return prediction


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = LSTMPredictor(
        input_size=25
    ).to(device)

    x = torch.randn(
        64, 100, 25,
        device=device
    )

    model.eval()

    with torch.no_grad():
        y = model(x)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(model)

    print("\nMODEL VALIDATION")
    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
    print("Trainable parameters:", parameters)
    print("Finite output:", torch.isfinite(y).all().item())
