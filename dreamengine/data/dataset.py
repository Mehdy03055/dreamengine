"""Échantillons d'entraînement du world model, lus depuis un cache `memmap` (D-008).

Un échantillon est une transition t d'un épisode : les 4 images et les 4 actions de contexte
(t-3 à t), puis l'image suivante (t+1), la récompense et la fin de partie de cette transition.
En début d'épisode, le contexte manquant répète la première image avec l'action « rien » (D-015).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from dreamengine.data.storage import EpisodeIndex
from dreamengine.games.base import SIZE

CONTEXT = 4
CACHE_VERSION = 1


def _signature(index: EpisodeIndex) -> str:
    ids = "\n".join(e["id"] for e in index.episodes)
    return hashlib.sha256(f"{CACHE_VERSION}\n{ids}".encode()).hexdigest()


def build_cache(index: EpisodeIndex, on_episode=None) -> Path:
    """Construit (ou réutilise) le cache `<data_dir>/cache/` correspondant exactement à l'index.

    `meta.json` est écrit en dernier : un cache interrompu en cours de construction est reconstruit.
    """
    cache = index.data_dir / "cache"
    meta_path = cache / "meta.json"
    signature = _signature(index)
    if meta_path.exists() and json.loads(meta_path.read_text())["signature"] == signature:
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    meta_path.unlink(missing_ok=True)

    entries = index.entries()
    longueurs = np.array([e["length"] for e in entries], dtype=np.int64)
    n_trans = int(longueurs.sum())
    trans_start = np.concatenate([[0], np.cumsum(longueurs)[:-1]]).astype(np.int64)
    frame_start = trans_start + np.arange(len(entries))  # chaque épisode a une image de plus que de transitions

    frames = np.lib.format.open_memmap(
        cache / "frames.npy", mode="w+", dtype=np.uint8, shape=(n_trans + len(entries), SIZE, SIZE, 3)
    )
    actions = np.empty(n_trans, dtype=np.uint8)
    rewards = np.empty(n_trans, dtype=np.int8)
    terminated = np.empty(n_trans, dtype=bool)
    for i, entry in enumerate(entries):
        ep = index.load_episode(entry)
        f0, t0, n = frame_start[i], trans_start[i], len(ep)
        frames[f0 : f0 + n + 1] = ep.frames
        actions[t0 : t0 + n] = ep.actions
        rewards[t0 : t0 + n] = ep.rewards
        terminated[t0 : t0 + n] = ep.terminated
        if on_episode is not None:
            on_episode(i, len(entries))
    frames.flush()
    del frames

    np.save(cache / "actions.npy", actions)
    np.save(cache / "rewards.npy", rewards)
    np.save(cache / "terminated.npy", terminated)
    np.save(cache / "episode_frame_start.npy", frame_start)
    np.save(cache / "episode_trans_start.npy", trans_start)
    np.save(cache / "episode_length.npy", longueurs)
    np.save(cache / "episode_is_val.npy", np.array([e["split"] == "val" for e in entries], dtype=bool))
    meta = {"signature": signature, "episodes": len(entries), "transitions": n_trans, "game": index.game}
    meta_path.write_text(json.dumps(meta, indent=1))
    return cache


class TransitionDataset(Dataset):
    """Transitions d'un split (`train` ou `val`) ; les images restent sur disque (memmap)."""

    def __init__(self, cache: Path, split: str) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split inconnu : {split}")
        self.cache = Path(cache)
        self.frame_start = np.load(self.cache / "episode_frame_start.npy")
        self.trans_start = np.load(self.cache / "episode_trans_start.npy")
        self.actions = np.load(self.cache / "actions.npy")
        self.rewards = np.load(self.cache / "rewards.npy")
        self.terminated = np.load(self.cache / "terminated.npy")
        longueurs = np.load(self.cache / "episode_length.npy")
        episodes = np.flatnonzero(np.load(self.cache / "episode_is_val.npy") == (split == "val"))
        self.sample_episode = np.repeat(episodes, longueurs[episodes]).astype(np.int32)
        self.sample_t = np.concatenate([np.arange(longueurs[e]) for e in episodes] or [np.empty(0)]).astype(np.int32)
        self._frames: np.ndarray | None = None  # ouvert à la demande, dans chaque processus

    @property
    def frames(self) -> np.ndarray:
        if self._frames is None:
            self._frames = np.load(self.cache / "frames.npy", mmap_mode="r")
        return self._frames

    def __getstate__(self) -> dict[str, Any]:
        # Sans cela, envoyer le dataset aux processus du DataLoader copierait toutes les images.
        return {**self.__dict__, "_frames": None}

    def __len__(self) -> int:
        return len(self.sample_episode)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        e, t = int(self.sample_episode[i]), int(self.sample_t[i])
        f0, t0 = self.frame_start[e], self.trans_start[e]
        ks = np.arange(t - CONTEXT + 1, t + 1)
        present = ks >= 0
        ks = np.maximum(ks, 0)
        obs = self.frames[f0 + ks]  # (4, 64, 64, 3), contexte complété par la première image
        actions = np.where(present, self.actions[t0 + ks], 0)  # action « rien » avant le début
        suivante = np.array(self.frames[f0 + t + 1])
        return {
            "obs": torch.from_numpy(obs).permute(0, 3, 1, 2),  # (4, 3, 64, 64) uint8
            "actions": torch.from_numpy(actions.astype(np.int64)),  # (4,)
            "next_obs": torch.from_numpy(suivante).permute(2, 0, 1),  # (3, 64, 64) uint8
            "reward": torch.tensor(int(self.rewards[t0 + t])),  # -1, 0 ou 1
            "terminated": torch.tensor(bool(self.terminated[t0 + t])),
        }


def event_stats(index: EpisodeIndex) -> dict[str, Any]:
    """Événements rares et score accumulé au fil des parties, lus dans les `.npz` sans charger les images.

    Le score accumulé au moment de chaque transition décrit l'état du jeu couvert par les données
    (pour Snake, la longueur du serpent moins 3) : c'est ce qui permet de vérifier D-012.
    """
    cumuls, n_pos, n_neg, n_fin = [], 0, 0, 0
    for entry in index.entries():
        with np.load(index.data_dir / entry["file"]) as f:
            rewards = f["rewards"]
        n_pos += int((rewards > 0).sum())
        n_neg += int((rewards < 0).sum())
        n_fin += int(entry["terminated"])
        cumuls.append(np.cumsum(rewards > 0))
    cumul = np.concatenate(cumuls) if cumuls else np.zeros(1)
    n = max(len(cumul), 1)
    return {
        "transitions": int(sum(len(c) for c in cumuls)),
        "recompense_pos": n_pos / n,
        "recompense_neg": n_neg / n,
        "fins": n_fin / n,
        "score_cumule": {f"p{q}": float(np.percentile(cumul, q)) for q in (50, 90, 99)} | {"max": int(cumul.max())},
    }


class SegmentDataset(Dataset):
    """Séquences de `seq_len` transitions consécutives d'un même épisode, pour le modèle récompense/fin.

    Une séquence peut commencer à n'importe quelle transition ; au-delà de la fin de l'épisode, elle est
    complétée et masquée (`mask` faux). `has_event[i]` dit si la séquence i contient une récompense non
    nulle ou une fin de partie : de quoi sur-échantillonner les événements rares (§6.3).
    """

    def __init__(self, cache: Path, split: str, seq_len: int) -> None:
        base = TransitionDataset(cache, split)
        self.base, self.seq_len = base, seq_len
        self.ep_len = np.load(Path(cache) / "episode_length.npy")
        evenement = (base.rewards != 0) | base.terminated
        cumul = np.concatenate([[0], np.cumsum(evenement)])
        e, t = base.sample_episode, base.sample_t.astype(np.int64)
        debut = base.trans_start[e] + t
        fin = base.trans_start[e] + np.minimum(t + seq_len, self.ep_len[e])
        self.has_event = cumul[fin] > cumul[debut]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        b, L = self.base, self.seq_len
        e, t = int(b.sample_episode[i]), int(b.sample_t[i])
        n = min(L, int(self.ep_len[e]) - t)
        f0, t0 = b.frame_start[e] + t, b.trans_start[e] + t
        frames = np.zeros((L + 1, SIZE, SIZE, 3), dtype=np.uint8)
        frames[: n + 1] = b.frames[f0 : f0 + n + 1]
        actions = np.zeros(L, dtype=np.int64)
        rewards = np.zeros(L, dtype=np.int64)
        terminated = np.zeros(L, dtype=bool)
        actions[:n], rewards[:n], terminated[:n] = (
            b.actions[t0 : t0 + n],
            b.rewards[t0 : t0 + n],
            b.terminated[t0 : t0 + n],
        )
        return {
            "frames": torch.from_numpy(frames).permute(0, 3, 1, 2),  # (L+1, 3, 64, 64) uint8
            "actions": torch.from_numpy(actions),
            "rewards": torch.from_numpy(rewards),  # -1, 0 ou 1
            "terminated": torch.from_numpy(terminated),
            "mask": torch.arange(L) < n,
        }
