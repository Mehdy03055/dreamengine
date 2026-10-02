"""Épisodes collectés : format en mémoire, fichiers `.npz` et index JSON."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


# --- fichiers d'épisodes ---------------------------------------------------------------------


def save_episode(path: Path, ep: Episode) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frames=ep.frames,
        actions=ep.actions,
        rewards=ep.rewards,
        terminated=ep.terminated,
        truncated=ep.truncated,
    )


def load_episode(path: Path) -> Episode:
    with np.load(path) as f:
        return Episode(**{k: f[k] for k in ("frames", "actions", "rewards", "terminated", "truncated")})


# --- index ----------------------------------------------------------------------------------


def split_of(episode_id: str, val_fraction: float) -> str:
    """Split d'un épisode, fixé par un hachage de son identifiant.

    Il ne dépend ni de l'ordre ni du nombre d'épisodes : en ajouter plus tard ne fait jamais
    passer un épisode existant de train à val ou l'inverse.
    """
    h = int.from_bytes(hashlib.sha256(episode_id.encode()).digest()[:8], "big")
    return "val" if h / 2**64 < val_fraction else "train"


def episode_entry(episode_id: str, ep: Episode, policy: str, seed: int, val_fraction: float) -> dict[str, Any]:
    return {
        "id": episode_id,
        "file": f"episodes/{episode_id}.npz",
        "length": len(ep),
        "policy": policy,
        "seed": seed,
        "score": ep.score,
        "n_pos": int((ep.rewards > 0).sum()),
        "n_neg": int((ep.rewards < 0).sum()),
        "terminated": bool(ep.terminated[-1]),
        "split": split_of(episode_id, val_fraction),
    }


class EpisodeIndex:
    """Index JSON des épisodes d'un jeu : `<data_dir>/index.json`, épisodes dans `<data_dir>/episodes/`."""

    VERSION = 1

    def __init__(self, data_dir: Path, game: str, episodes: list[dict[str, Any]] | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.game = game
        self.episodes = episodes or []

    @property
    def path(self) -> Path:
        return self.data_dir / "index.json"

    @classmethod
    def load(cls, data_dir: Path, game: str) -> EpisodeIndex:
        """Charge l'index, ou en crée un vide s'il n'existe pas encore."""
        path = Path(data_dir) / "index.json"
        if not path.exists():
            return cls(data_dir, game)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("game") != game:
            raise ValueError(f"{path} contient des épisodes de « {raw.get('game')} », pas de « {game} »")
        return cls(data_dir, game, raw["episodes"])

    def save(self) -> None:
        """Écriture atomique : une interruption ne laisse jamais un index à moitié écrit."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        payload = {"version": self.VERSION, "game": self.game, "episodes": self.episodes}
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, entries: list[dict[str, Any]]) -> None:
        connus = {e["id"] for e in self.episodes}
        doublons = [e["id"] for e in entries if e["id"] in connus]
        if doublons:
            raise ValueError(f"épisodes déjà présents dans l'index : {doublons[:5]}")
        self.episodes.extend(entries)
        self.episodes.sort(key=lambda e: e["id"])

    def next_session(self) -> int:
        """Numéro de la prochaine session de collecte (préfixe des identifiants d'épisodes)."""
        return 1 + max((int(e["id"].split("-")[0]) for e in self.episodes), default=-1)

    def entries(self, split: str | None = None) -> list[dict[str, Any]]:
        return [e for e in self.episodes if split is None or e["split"] == split]

    def load_episode(self, entry: dict[str, Any]) -> Episode:
        return load_episode(self.data_dir / entry["file"])

    def summary(self) -> dict[str, Any]:
        par_politique: dict[str, dict[str, float]] = {}
        for e in self.episodes:
            s = par_politique.setdefault(e["policy"], {"episodes": 0, "transitions": 0, "score": 0})
            s["episodes"] += 1
            s["transitions"] += e["length"]
            s["score"] += e["score"]
        return {
            "episodes": len(self.episodes),
            "transitions": sum(e["length"] for e in self.episodes),
            "val_episodes": len(self.entries("val")),
            "val_transitions": sum(e["length"] for e in self.entries("val")),
            "recompenses_pos": sum(e["n_pos"] for e in self.episodes),
            "recompenses_neg": sum(e["n_neg"] for e in self.episodes),
            "par_politique": par_politique,
        }
