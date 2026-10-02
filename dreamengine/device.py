"""Choix automatique du matériel : cuda > mps > cpu (le code reste portable)."""

from __future__ import annotations

import torch


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device):
    """bf16 sur CUDA (D-003), précision normale ailleurs."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
