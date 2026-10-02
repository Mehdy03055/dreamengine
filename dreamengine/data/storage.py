"""Épisodes collectés : format en mémoire, fichiers `.npz` et index JSON."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Episode:
    """Un épisode de T transitions : T + 1 images (l'image initiale, puis une après chaque action)."""

    frames: np.ndarray  # [T+1, 64, 64, 3] uint8
    actions: np.ndarray  # [T] uint8
    rewards: np.ndarray  # [T] int8, dans {-1, 0, 1}
    terminated: np.ndarray  # [T] bool
    truncated: np.ndarray  # [T] bool

    def __len__(self) -> int:
        return len(self.actions)

    @property
    def score(self) -> int:
        return int(self.rewards.sum())
