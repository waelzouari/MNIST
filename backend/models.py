import torch
import torch.nn as nn


def make_activation(name: str) -> nn.Module:
    activations = {
        "Sigmoid": nn.Sigmoid,
        "Tanh": nn.Tanh,
        "ReLU": nn.ReLU,
        "LeakyReLU": lambda: nn.LeakyReLU(0.01),
        "SiLU": nn.SiLU,
        "GELU": nn.GELU,
    }
    if name not in activations:
        raise ValueError(f"Activation non prise en charge: {name}")
    return activations[name]()


class SwiGLULayer(nn.Module):
    """Projection SwiGLU explicite : SiLU(gate) * value."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.projection = nn.Linear(input_dim, output_dim * 2)

    def forward(self, x):
        gate, value = self.projection(x).chunk(2, dim=-1)
        return nn.functional.silu(gate) * value


class AutoEncoderClassifier(nn.Module):
    """Architecture configurable utilisée uniquement pour les essais locaux."""

    def __init__(self, activation: str = "Tanh", dropout: float = 0.0):
        super().__init__()
        if activation == "SwiGLU":
            encoder_layers = [SwiGLULayer(784, 256), SwiGLULayer(256, 64)]
            decoder_layers = [SwiGLULayer(64, 256), nn.Linear(256, 784), nn.Sigmoid()]
        else:
            encoder_layers = [
                nn.Linear(784, 256), make_activation(activation),
                nn.Dropout(dropout), nn.Linear(256, 64), make_activation(activation),
            ]
            decoder_layers = [
                nn.Linear(64, 256), make_activation(activation),
                nn.Dropout(dropout), nn.Linear(256, 784), nn.Sigmoid(),
            ]
        self.encoder = nn.Sequential(*encoder_layers)
        self.decoder = nn.Sequential(*decoder_layers)
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        x = x.reshape(x.size(0), -1)
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        logits = self.classifier(latent)
        return reconstruction, logits, latent


class FinalAutoEncoderClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(784, 256),
            nn.Tanh(),
            nn.Linear(256, 64),
            nn.Tanh()
        )

        self.decoder = nn.Sequential(
            nn.Linear(64, 256),
            nn.Tanh(),
            nn.Linear(256, 784),
            nn.Sigmoid()
        )

        self.classifier = nn.Linear(64, 10)

    def forward(self, x):

        x = x.reshape(x.size(0), -1)

        z = self.encoder(x)

        reconstruction = self.decoder(z)

        logits = self.classifier(z)

        return reconstruction, logits, z
