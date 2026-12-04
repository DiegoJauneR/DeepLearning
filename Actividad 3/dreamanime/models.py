"""Autoencoder y VAE convolucionales para rostros RGB de 64 x 64 píxeles.

Ambos modelos comparten encoder y decoder, de modo que la comparación se
concentra en el objetivo de aprendizaje y la distribución del espacio latente.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _groups(channels: int) -> int:
    """Selecciona grupos compatibles también con modelos pequeños de prueba."""
    return next(group for group in (8, 4, 2, 1) if channels % group == 0)


def _encoder(base_channels: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = 3
    for multiplier in (1, 2, 4, 8):
        channels = base_channels * multiplier
        layers.extend(
            [
                nn.Conv2d(previous, channels, 4, stride=2, padding=1),
                nn.GroupNorm(_groups(channels), channels),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        )
        previous = channels
    return nn.Sequential(*layers)


def _decoder(base_channels: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = base_channels * 8
    for multiplier in (4, 2, 1):
        channels = base_channels * multiplier
        layers.extend(
            [
                nn.ConvTranspose2d(previous, channels, 4, stride=2, padding=1),
                nn.GroupNorm(_groups(channels), channels),
                nn.ReLU(inplace=True),
            ]
        )
        previous = channels
    layers.extend([nn.ConvTranspose2d(previous, 3, 4, stride=2, padding=1), nn.Tanh()])
    return nn.Sequential(*layers)


class _ConvolutionalModel(nn.Module):
    """Componentes compartidos; no define una distribución latente por sí solo."""

    def __init__(self, latent_dim: int, base_channels: int) -> None:
        super().__init__()
        if latent_dim < 1 or base_channels < 1:
            raise ValueError("latent_dim y base_channels deben ser positivos.")
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.feature_dim = base_channels * 8 * 4 * 4
        self.encoder = _encoder(base_channels)
        self.from_latent = nn.Linear(latent_dim, self.feature_dim)
        self.decoder = _decoder(base_channels)

    def _features(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 64, 64):
            raise ValueError("Se espera un tensor de tamaño (batch, 3, 64, 64).")
        return self.encoder(x).flatten(start_dim=1)

    def decode(self, z: Tensor) -> Tensor:
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(f"z debe tener tamaño (batch, {self.latent_dim}).")
        features = self.from_latent(z).reshape(-1, self.base_channels * 8, 4, 4)
        return self.decoder(features)


class Autoencoder(_ConvolutionalModel):
    """AE determinista: compresión y reconstrucción, sin prior generativo."""

    model_type = "ae"

    def __init__(self, latent_dim: int = 64, base_channels: int = 32) -> None:
        super().__init__(latent_dim, base_channels)
        self.to_latent = nn.Linear(self.feature_dim, latent_dim)

    def encode(self, x: Tensor) -> Tensor:
        return self.to_latent(self._features(x))

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))


class VariationalAutoencoder(_ConvolutionalModel):
    """VAE gaussiano diagonal con truco de reparametrización.

    Durante entrenamiento se muestrea q(z|x). En modo eval se reconstruye desde
    mu para hacer comparables las métricas; para generar se usa decode(z) con
    z ~ N(0, I), independientemente de una imagen de entrada.
    """

    model_type = "vae"

    def __init__(self, latent_dim: int = 64, base_channels: int = 32) -> None:
        super().__init__(latent_dim, base_channels)
        self.to_mu = nn.Linear(self.feature_dim, latent_dim)
        self.to_logvar = nn.Linear(self.feature_dim, latent_dim)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        features = self._features(x)
        # Acotación numérica: exp(logvar) debe permanecer finito.
        return self.to_mu(features), self.to_logvar(features).clamp(-20.0, 20.0)

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu
        return self.decode(z), mu, logvar


def build_model(
    model_type: str, latent_dim: int = 64, base_channels: int = 32
) -> Autoencoder | VariationalAutoencoder:
    """Construye una arquitectura; los nombres admitidos son 'ae' y 'vae'."""
    constructors = {"ae": Autoencoder, "vae": VariationalAutoencoder}
    try:
        constructor = constructors[model_type.lower()]
    except KeyError as error:
        raise ValueError("model_type debe ser 'ae' o 'vae'.") from error
    return constructor(latent_dim=latent_dim, base_channels=base_channels)
