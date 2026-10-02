"""U-Net 2D du world model, conditionné par normalisation adaptative (comme DIAMOND, D-029).

Entrée : l'image bruitée à débruiter et les 4 images de contexte, concaténées sur les canaux.
Conditionnement : un vecteur qui combine le niveau de bruit de l'image, les 4 actions et le
niveau de bruit ajouté au contexte ; il module chaque normalisation du réseau.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

GN_GROUP_SIZE = 32  # canaux par groupe de GroupNorm


def _groups(channels: int) -> int:
    return max(1, channels // GN_GROUP_SIZE)


class FourierFeatures(nn.Module):
    """Encode un scalaire (niveau de bruit) en un vecteur de sinus et cosinus à fréquences aléatoires fixes."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("weight", torch.randn(1, dim // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = 2 * math.pi * x[:, None] @ self.weight
        return torch.cat([f.cos(), f.sin()], dim=-1)


class AdaGroupNorm(nn.Module):
    def __init__(self, channels: int, cond: int) -> None:
        super().__init__()
        self.groups = _groups(channels)
        self.proj = nn.Linear(cond, 2 * channels)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(c)[:, :, None, None].chunk(2, dim=1)
        return F.group_norm(x, self.groups) * (1 + scale) + shift


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, cond: int) -> None:
        super().__init__()
        self.norm1 = AdaGroupNorm(c_in, cond)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2 = AdaGroupNorm(c_out, cond)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x, c)))
        h = self.conv2(F.silu(self.norm2(h, c)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Pile descendante, milieu, pile montante avec connexions de saut ; une résolution divisée par 2 par niveau."""

    def __init__(self, c_in: int, channels: list[int], depths: list[int], cond: int) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(c_in, channels[0], 3, padding=1)
        self.down, self.downsample = nn.ModuleList(), nn.ModuleList()
        c_prev = channels[0]
        for i, (c, d) in enumerate(zip(channels, depths, strict=True)):
            self.down.append(nn.ModuleList([ResBlock(c_prev if j == 0 else c, c, cond) for j in range(d)]))
            dernier = i == len(channels) - 1
            self.downsample.append(nn.Identity() if dernier else nn.Conv2d(c, c, 3, stride=2, padding=1))
            c_prev = c
        self.mid = nn.ModuleList([ResBlock(c_prev, c_prev, cond) for _ in range(2)])
        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(channels))):
            c, d = channels[i], depths[i]
            dernier = i == len(channels) - 1
            self.upsample.append(nn.Identity() if dernier else nn.Upsample(scale_factor=2, mode="nearest"))
            self.up.append(nn.ModuleList([ResBlock(c_prev + c if j == 0 else c, c, cond) for j in range(d + 1)]))
            c_prev = c
        self.out_channels = c_prev

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        skips = []
        for blocks, ds in zip(self.down, self.downsample, strict=True):
            for b in blocks:
                h = b(h, c)
            skips.append(h)
            h = ds(h)
        for b in self.mid:
            h = b(h, c)
        for blocks, us in zip(self.up, self.upsample, strict=True):
            h = torch.cat([us(h), skips.pop()], dim=1)
            for b in blocks:
                h = b(h, c)
        return h


class DenoiserNet(nn.Module):
    """Réseau brut du dénoiseur ; le préconditionnement EDM est dans `diffusion.py`."""

    def __init__(
        self,
        num_actions: int,
        context: int = 4,
        channels: list[int] | None = None,
        depths: list[int] | None = None,
        cond: int = 256,
        img_channels: int = 3,
    ) -> None:
        super().__init__()
        channels = channels or [64, 64, 64, 64]
        depths = depths or [2, 2, 2, 2]
        self.noise_emb = FourierFeatures(cond)
        self.ctx_noise_emb = FourierFeatures(cond)
        self.action_emb = nn.Embedding(num_actions, cond // context)
        self.cond_proj = nn.Sequential(nn.Linear(cond, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.unet = UNet((context + 1) * img_channels, channels, depths, cond)
        self.norm_out = nn.GroupNorm(_groups(self.unet.out_channels), self.unet.out_channels)
        self.conv_out = nn.Conv2d(self.unet.out_channels, img_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)  # le réseau part d'une sortie nulle (D-029)
        nn.init.zeros_(self.conv_out.bias)

    def forward(
        self,
        noisy: torch.Tensor,  # (B, 3, H, W), déjà multiplié par c_in
        c_noise: torch.Tensor,  # (B,)
        context: torch.Tensor,  # (B, 4 * 3, H, W)
        actions: torch.Tensor,  # (B, 4) entiers
        c_noise_ctx: torch.Tensor,  # (B,)
    ) -> torch.Tensor:
        emb = self.noise_emb(c_noise) + self.action_emb(actions).flatten(1) + self.ctx_noise_emb(c_noise_ctx)
        c = self.cond_proj(emb)
        h = self.unet(torch.cat([context, noisy], dim=1), c)
        return self.conv_out(F.silu(self.norm_out(h)))
