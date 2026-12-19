
import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_size=25,
        hidden_size=64,
        latent_size=32,
        num_layers=2,
        dropout=0.2
    ):

        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_layers = num_layers

        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Latent representation
        self.to_latent = nn.Linear(
            hidden_size,
            latent_size
        )

        # Decoder
        self.decoder = nn.LSTM(
            input_size=latent_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Reconstruction layer
        self.output_layer = nn.Linear(
            hidden_size,
            input_size
        )

    def encode(self, x):

        _, (hidden, _) = self.encoder(x)

        latent = self.to_latent(
            hidden[-1]
        )

        return latent

    def decode(self, latent, sequence_length):

        decoder_input = latent.unsqueeze(1).repeat(
            1,
            sequence_length,
            1
        )

        decoded, _ = self.decoder(
            decoder_input
        )

        reconstruction = self.output_layer(
            decoded
        )

        return reconstruction

    def forward(self, x):

        sequence_length = x.size(1)

        latent = self.encode(x)

        reconstruction = self.decode(
            latent,
            sequence_length
        )

        return reconstruction


if __name__ == "__main__":

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = LSTMAutoencoder(
        input_size=25,
        hidden_size=64,
        latent_size=32,
        num_layers=2,
        dropout=0.2
    ).to(device)

    x = torch.randn(
        64,
        100,
        25,
        device=device
    )

    model.eval()

    with torch.inference_mode():

        latent = model.encode(x)

        reconstruction = model(x)

        loss = nn.MSELoss()(
            reconstruction,
            x
        )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 60)
    print("LSTM AUTOENCODER MODEL VALIDATION")
    print("=" * 60)

    print(model)

    print("\nDevice:", device)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("\nInput shape:", x.shape)
    print("Latent shape:", latent.shape)

    print(
        "Reconstruction shape:",
        reconstruction.shape
    )

    print("Trainable parameters:", parameters)

    print(
        "Reconstruction loss:",
        loss.item()
    )

    print(
        "Finite latent:",
        torch.isfinite(latent).all().item()
    )

    print(
        "Finite reconstruction:",
        torch.isfinite(reconstruction).all().item()
    )

    assert latent.shape == (64, 32)

    assert reconstruction.shape == x.shape

    assert torch.isfinite(latent).all()

    assert torch.isfinite(reconstruction).all()

    print("\n" + "=" * 60)
    print("MODEL VALIDATION COMPLETED")
    print("=" * 60)
