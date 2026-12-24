"""
Convolutional Autoencoder Baseline for Industrial Anomaly Detection
===================================================================
Trained exclusively on normal product images (input range [0, 1]).
Anomalies are detected from pixel-wise reconstruction errors.
"""

from typing import Literal

import torch
import torch.nn as nn

ScoreMethod = Literal["mean", "max", "topk_mean"]


class ConvAutoencoder(nn.Module):
    """Symmetric convolutional autoencoder for 256x256 RGB images."""

    def __init__(self, in_channels: int = 3, latent_channels: int = 64) -> None:
        super().__init__()

        # Encoder: 256 -> 128 -> 64 -> 32 -> 16
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # Bottleneck compression to discourage identity copying
            nn.Conv2d(256, latent_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(latent_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Decoder: 16 -> 32 -> 64 -> 128 -> 256
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # Keep output in [0, 1] matching unnormalized inputs
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z)

    @staticmethod
    def compute_anomaly_map(
        inputs: torch.Tensor, reconstructions: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-pixel MSE error map averaged over RGB channels: (B, 1, H, W)."""
        return ((inputs - reconstructions) ** 2).mean(dim=1, keepdim=True)

    @staticmethod
    def compute_anomaly_score(
        anomaly_map: torch.Tensor,
        method: ScoreMethod = "topk_mean",
        top_ratio: float = 0.01,
    ) -> torch.Tensor:
        """Aggregate each image's anomaly map (B, 1, H, W) into one scalar score (B,)."""
        flat = anomaly_map.flatten(start_dim=1)
        if method == "mean":
            return flat.mean(dim=1)
        if method == "max":
            return flat.max(dim=1).values
        if method == "topk_mean":
            k = max(1, int(flat.shape[1] * top_ratio))
            return torch.topk(flat, k=k, dim=1).values.mean(dim=1)
        raise ValueError(
            f"Unknown score method '{method}'. Expected 'mean', 'max', or 'topk_mean'."
        )


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)