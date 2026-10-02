"""Politiques de collecte et déroulement d'un épisode (cahier des charges, §6.2).

Trois politiques : aléatoire, heuristique (propre à chaque jeu) et heuristique bruitée
(action aléatoire avec probabilité epsilon). Leur mélange est compté en transitions (D-012).
"""

from __future__ import annotations

import numpy as np

from dreamengine.data.storage import Episode
from dreamengine.games.base import DreamGame

POLICIES = ("random", "heuristic", "noisy")


def choose_action(env: DreamGame, policy: str, rng: np.random.Generator, epsilon: float) -> int:
    if policy == "random" or (policy == "noisy" and rng.random() < epsilon):
        return int(rng.integers(env.action_space.n))
    if policy in ("heuristic", "noisy"):
        return env.heuristic_action()
    raise ValueError(f"politique inconnue : {policy} (attendu : {', '.join(POLICIES)})")


def run_episode(env: DreamGame, policy: str, seed: int, rng: np.random.Generator, epsilon: float) -> Episode:
    """Joue un épisode complet ; `seed` fixe le jeu, `rng` les choix aléatoires de la politique."""
    obs, _ = env.reset(seed=seed)
    frames, actions, rewards, terminated, truncated = [obs], [], [], [], []
    done = False
    while not done:
        action = choose_action(env, policy, rng, epsilon)
        obs, reward, term, trunc, _ = env.step(action)
        frames.append(obs)
        actions.append(action)
        rewards.append(reward)
        terminated.append(term)
        truncated.append(trunc)
        done = term or trunc
    return Episode(
        frames=np.stack(frames),
        actions=np.asarray(actions, dtype=np.uint8),
        rewards=np.asarray(rewards, dtype=np.int8),
        terminated=np.asarray(terminated, dtype=bool),
        truncated=np.asarray(truncated, dtype=bool),
    )


class MixScheduler:
    """Choisit la politique de l'épisode suivant : celle qui est le plus en retard sur sa part de transitions."""

    def __init__(self, mix: dict[str, float]) -> None:
        unknown = set(mix) - set(POLICIES)
        if unknown:
            raise ValueError(f"politiques inconnues : {sorted(unknown)}")
        self.targets = {p: mix.get(p, 0.0) for p in POLICIES}
        self.counts = dict.fromkeys(POLICIES, 0)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def next_policy(self) -> str:
        actives = [p for p in POLICIES if self.targets[p] > 0]
        return max(actives, key=lambda p: self.targets[p] * self.total - self.counts[p])

    def add(self, policy: str, transitions: int) -> None:
        self.counts[policy] += transitions

    def shares(self) -> dict[str, float]:
        total = max(self.total, 1)
        return {p: n / total for p, n in self.counts.items()}
