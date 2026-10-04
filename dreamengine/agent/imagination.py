"""L'imagination : de courtes parties jouées par l'agent dans le rêve (§6.6).

Chaque trajectoire part d'un contexte réel tiré des données d'entraînement (4 images et les 3 touches
qui les séparent). La mémoire de l'agent est mise en route sur ce contexte, puis l'agent joue H pas :
à chaque pas il tire une touche, et le rêve (world model et modèle récompense/fin) renvoie l'image
suivante, le point marqué et la fin de partie prédits. Le vrai jeu n'intervient jamais.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from dreamengine.agent.actor_critic import ActorCritic
from dreamengine.data.dataset import TransitionDataset
from dreamengine.world_model.diffusion import to_unit


@dataclass
class Trajectoires:
    """Un lot de B trajectoires imaginées de H pas."""

    actions: torch.Tensor  # (B, H)
    log_probs: torch.Tensor  # (B, H), avec gradient
    entropie: torch.Tensor  # (B, H), avec gradient
    valeurs: torch.Tensor  # (B, H + 1), avec gradient ; la dernière sert à estimer la suite
    recompenses: torch.Tensor  # (B, H) dans {-1, 0, 1}
    fins: torch.Tensor  # (B, H) booléen : fin de partie prédite à ce pas
    masque: torch.Tensor  # (B, H) booléen : pas joué avant toute fin de partie
    contexte: torch.Tensor | None = None  # (B, 3, 3, H, W) : images de mise en route de la mémoire
    images: torch.Tensor | None = None  # (B, H + 1, 3, H, W) : images vues, pour rejouer la trajectoire


class Contextes:
    """Contextes de départ réels, tirés des données d'entraînement uniquement (jamais de la validation)."""

    def __init__(self, cache: Path, seed: int) -> None:
        self.data = TransitionDataset(cache, "train")
        self.seed = seed
        if len(self.data) == 0:
            raise ValueError("aucune transition d'entraînement dans le cache")

    def tirer(self, n: int, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Renvoie les images (n, 4, H, W, 3) uint8, les touches qui les séparent (n, 3) et les indices tirés."""
        idx = np.random.default_rng([self.seed, step]).integers(len(self.data), size=n)
        items = [self.data[int(i)] for i in idx]
        frames = np.stack([it["obs"].permute(0, 2, 3, 1).numpy() for it in items])
        actions = np.stack([it["actions"][:3].numpy() for it in items])
        return frames, actions, idx


def masque_avant_fin(fins: torch.Tensor) -> torch.Tensor:
    """Vrai pour les pas joués avant toute fin de partie ; le pas où la partie finit compte encore."""
    finies_avant = (fins.long().cumsum(1) - fins.long()) > 0
    return ~finies_avant


def imaginer(agent: ActorCritic, env, frames: np.ndarray, actions: np.ndarray, horizon: int) -> Trajectoires:
    """Joue `horizon` pas dans le rêve `env` (un `DreamEnv`) à partir de contextes réels."""
    env.reset(frames, actions)
    with torch.no_grad():
        state = agent.burn_in(env.ctx[:, :-1])  # le contexte, que l'agent voit sans décider
    contexte, obs = env.ctx[:, :-1], env.ctx[:, -1]
    vues = [obs]
    sorties: dict[str, list[torch.Tensor]] = {k: [] for k in ("a", "lp", "ent", "v", "r", "fin")}
    finies = torch.zeros(len(frames), dtype=torch.bool, device=env.ctx.device)
    for _ in range(horizon):
        logits, valeur, state = agent(obs, state)
        loi = Categorical(logits=logits.float())
        a = loi.sample()
        image, recompense, fin = env.step(a, actifs=~finies)  # les parties finies ne sont plus générées
        finies = finies | fin.bool()
        obs = to_unit(image.permute(0, 3, 1, 2))
        vues.append(obs)
        for k, x in zip(sorties, (a, loi.log_prob(a), loi.entropy(), valeur, recompense, fin), strict=True):
            sorties[k].append(x)
    sorties["v"].append(agent(obs, state)[1])
    pile = {k: torch.stack(x, dim=1) for k, x in sorties.items()}
    return Trajectoires(
        actions=pile["a"],
        log_probs=pile["lp"],
        entropie=pile["ent"],
        valeurs=pile["v"],
        recompenses=pile["r"].float(),
        fins=pile["fin"].bool(),
        masque=masque_avant_fin(pile["fin"].bool()),
        contexte=contexte,
        images=torch.stack(vues, dim=1),
    )


@torch.no_grad()
def rejouer_valeurs(critique: ActorCritic, traj: Trajectoires) -> torch.Tensor:
    """Valeurs (B, H + 1) que donne `critique` (le critique de référence, D-045) sur les images d'une trajectoire."""
    state = critique.burn_in(traj.contexte)
    valeurs = []
    for t in range(traj.images.shape[1]):
        _, v, state = critique(traj.images[:, t], state)
        valeurs.append(v)
    return torch.stack(valeurs, dim=1)
