"""CPU-compatible conditional VAE and optional latent-space discriminator.

Conditions are numeric and already standardized. The discriminator observes z
only: it does not assess, classify, or reward the appearance of heightmaps.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConditionalVAE(nn.Module):
    def __init__(self, resolution: int, condition_dim: int, latent_dim: int = 16,
                 base_channels: int = 16):
        super().__init__()
        if resolution < 16 or resolution % 8:
            raise ValueError("resolution must be at least 16 and divisible by 8")
        if min(condition_dim, latent_dim, base_channels) < 1:
            raise ValueError("condition_dim, latent_dim, base_channels must be positive")
        self.resolution = resolution
        self.condition_dim = condition_dim
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.side = resolution // 8
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, base_channels, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        )
        features = base_channels * 4 * self.side * self.side
        self.encoder_hidden = nn.Sequential(nn.Linear(features + condition_dim, 128), nn.LeakyReLU(0.2))
        self.to_mean = nn.Linear(128, latent_dim)
        self.to_logvar = nn.Linear(128, latent_dim)
        self.decoder_hidden = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, features), nn.LeakyReLU(0.2))
        # Upsampling avoids the periodic overlap artifacts of transposed convolutions.
        self.decoder_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels, 1, 3, padding=1), nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder_hidden(torch.cat((self.encoder_conv(x).flatten(1), c), dim=1))
        return self.to_mean(hidden), self.to_logvar(hidden).clamp(-12, 8)

    @staticmethod
    def sample(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        hidden = self.decoder_hidden(torch.cat((z, c), dim=1))
        hidden = hidden.reshape(-1, self.base_channels * 4, self.side, self.side)
        return self.decoder_conv(hidden)

    def forward(self, x: torch.Tensor, c: torch.Tensor, *, sample: bool = True):
        mean, logvar = self.encode(x, c)
        z = self.sample(mean, logvar) if sample else mean
        return self.decode(z, c), mean, logvar, z


class LatentDiscriminator(nn.Module):
    """Compare samples of encoder z with N(0, I); does not see c or geometry."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, 64), nn.LeakyReLU(0.2),
                                 nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def loss_terms(pred: torch.Tensor, target: torch.Tensor, mean: torch.Tensor,
               logvar: torch.Tensor, *, reconstruction_mode: str = "l1",
               foreground_threshold: float = 0.05) -> dict[str, torch.Tensor]:
    # KL summed over latent dimensions and averaged across the batch.
    kl = -0.5 * (1 + logvar - mean.square() - logvar.exp()).sum(dim=1).mean()
    # TV is optional; its weight defaults to zero because it can erase fins/grooves.
    tv = ((pred[..., 1:] - pred[..., :-1]).abs().mean() +
          (pred[..., 1:, :] - pred[..., :-1, :]).abs().mean()) / 2
    mae = F.l1_loss(pred, target)
    if reconstruction_mode == "l1":
        reconstruction = mae
    elif reconstruction_mode == "balanced":
        # Treat foreground and background equally per sample. If a sample has
        # only one group, use that group's mean rather than halving its loss.
        absolute_error = (pred - target).abs().flatten(1)
        foreground = (target >= foreground_threshold).flatten(1)
        foreground_count = foreground.sum(dim=1)
        background_count = (~foreground).sum(dim=1)
        foreground_loss = (absolute_error * foreground).sum(dim=1) / foreground_count.clamp_min(1)
        background_loss = (absolute_error * (~foreground)).sum(dim=1) / background_count.clamp_min(1)
        has_foreground = foreground_count > 0
        has_background = background_count > 0
        valid_groups = has_foreground.to(pred.dtype) + has_background.to(pred.dtype)
        reconstruction = ((foreground_loss + background_loss) / valid_groups).mean()
    else:
        raise ValueError("reconstruction_mode must be 'l1' or 'balanced'")
    return {"reconstruction": reconstruction, "mae": mae, "kl": kl, "tv": tv}
