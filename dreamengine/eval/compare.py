"""Le rêve et le vrai jeu côte à côte, avec les mêmes touches (§6.5, §6.7).

`Comparaison` fait avancer ensemble un lot de parties : chaque vraie partie et son rêve partent de la
même première image (répétée, D-015) et reçoivent les mêmes touches. Les deux restent comparables
jusqu'à la fin de l'une ou l'autre, ou jusqu'au premier hasard tiré en cours de partie (Snake : la
nouvelle pomme, D-025) : après, ils peuvent légitimement diverger.

Sert à `dream compare` et à la recherche des « exploits du rêve » : les points que le rêve accorde
alors que le vrai jeu, avec les mêmes touches, ne les donne pas.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from dreamengine.agent.actor_critic import ActorCritic, Joueur
from dreamengine.games.base import DreamGame
from dreamengine.world_model.diffusion import to_unit


@dataclass
class Pas:
    """Ce que rend un pas de comparaison, pour un lot de B parties."""

    reve: np.ndarray  # (B, H, W, 3) image rêvée
    vrai: np.ndarray  # (B, H, W, 3) vraie image
    recompense_reve: np.ndarray  # (B,)
    recompense_vraie: np.ndarray  # (B,)
    fin_reve: np.ndarray  # (B,) booléen
    fin_vraie: np.ndarray  # (B,) booléen
    comparable: np.ndarray  # (B,) booléen : ce pas compte pour la comparaison


class Comparaison:
    def __init__(self, dream, make_env: Callable[[], DreamGame], graines: list[int]) -> None:
        self.dream, self.graines = dream, list(graines)
        self.envs = [make_env() for _ in self.graines]
        self.hasard_sur_point = type(self.envs[0]).random_on_reward

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Renvoie les premières images, rêvée et vraie (identiques au départ)."""
        vrai = np.stack([env.reset(seed=g)[0] for env, g in zip(self.envs, self.graines, strict=True)])
        n = len(self.graines)
        self.dream.reset(np.repeat(vrai[:, None], 4, axis=1), np.zeros((n, 3), dtype=np.int64))
        self.reve, self.vrai = vrai.copy(), vrai.copy()
        self.actif_reve, self.actif_vrai = np.ones(n, dtype=bool), np.ones(n, dtype=bool)
        self.diverge = np.zeros(n, dtype=bool)  # un hasard a été tiré : plus de comparaison possible
        self.score_reve, self.score_vrai = np.zeros(n), np.zeros(n)
        self.pas = 0
        return self.reve.copy(), self.vrai.copy()

    @property
    def en_cours(self) -> np.ndarray:
        return self.actif_reve | self.actif_vrai

    def step(self, actions) -> Pas:
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        comparable = self.actif_reve & self.actif_vrai & ~self.diverge
        n = len(actions)
        r_vrai, fin_vrai = np.zeros(n), np.zeros(n, dtype=bool)
        for i in np.flatnonzero(self.actif_vrai):
            self.vrai[i], r, term, trunc, _ = self.envs[i].step(int(actions[i]))
            r_vrai[i], fin_vrai[i] = r, term
            self.actif_vrai[i] = not (term or trunc)
        image, r_reve, fin_reve = self.dream.step(torch.as_tensor(actions), actifs=self.actif_reve.copy())
        r_reve = r_reve.cpu().numpy().astype(float) * self.actif_reve
        fin_reve = fin_reve.cpu().numpy().astype(bool) & self.actif_reve
        self.reve = image.cpu().numpy().copy()
        self.actif_reve &= ~fin_reve
        if self.hasard_sur_point:
            self.diverge |= r_vrai > 0
        self.score_reve += r_reve
        self.score_vrai += r_vrai
        self.pas += 1
        return Pas(self.reve.copy(), self.vrai.copy(), r_reve, r_vrai, fin_reve, fin_vrai, comparable)


def apparier(t_reve: list[int], t_vrai: list[int], tolerance: int = 1) -> tuple[int, list[int], list[int]]:
    """Apparie deux listes d'instants d'événements à `tolerance` pas près.

    Renvoie le nombre d'événements concordants, les instants rêvés sans vrai équivalent (inventés)
    et les vrais instants sans équivalent rêvé (manqués).
    """
    restants = sorted(t_vrai)
    concordants, inventes = 0, []
    for t in sorted(t_reve):
        proche = next((v for v in restants if abs(v - t) <= tolerance), None)
        if proche is None:
            inventes.append(t)
        else:
            restants.remove(proche)
            concordants += 1
    return concordants, inventes, restants


@dataclass
class _Partie:
    points_reve: list[int] = field(default_factory=list)
    points_vrais: list[int] = field(default_factory=list)
    fin_reve: list[int] = field(default_factory=list)
    fin_vraie: list[int] = field(default_factory=list)
    pas_comparables: int = 0


@torch.no_grad()
def chercher_exploits(
    agent: ActorCritic,
    dream,
    make_env: Callable[[], DreamGame],
    graines: list[int],
    max_steps: int,
    device: torch.device,
    memoire: int = 0,
    n_clips: int = 10,
    avant: int = 10,
    apres: int = 5,
) -> dict[str, Any]:
    """L'agent joue dans le rêve ; les mêmes touches sont rejouées dans le vrai jeu (§6.7).

    Sur les pas comparables, compte les points et fins de partie concordants, inventés par le rêve
    (exploits) et manqués par lui, à un pas près. Garde les images rêve | vrai jeu autour des premiers
    exploits (`n_clips`), de `avant` pas avant à `apres` pas après.
    """
    comp = Comparaison(dream, make_env, graines)
    reve, _ = comp.reset()
    joueur = Joueur(agent, memoire)
    joueur.debut(to_unit(torch.from_numpy(reve).to(device).permute(0, 3, 1, 2)))
    rngs = [np.random.default_rng([g, 3]) for g in graines]
    parties = [_Partie() for _ in graines]
    tampons = [deque(maxlen=avant + apres + 1) for _ in graines]
    en_attente: list[tuple[int, int, str]] = []  # (partie, pas, nature) : exploits à confirmer
    clips: list[dict[str, Any]] = []
    for i in range(len(graines)):
        tampons[i].append((reve[i], comp.vrai[i].copy()))

    def confirmer(i: int, t: int, nature: str) -> None:
        p = parties[i]
        if nature == "point_invente":
            _, inventes, _ = apparier(p.points_reve, p.points_vrais)
            garde = t in inventes
        else:  # mort oubliée : la vraie partie finit, pas le rêve
            _, _, oubliees = apparier(p.fin_reve, p.fin_vraie)
            garde = t in oubliees
        if garde and len(clips) < n_clips:
            images = list(tampons[i])
            clips.append({"graine": graines[i], "pas": t, "nature": nature, "images": images})

    derniere = np.zeros(len(graines), dtype=int)  # dernier pas comparable de chaque partie
    for t in range(1, max_steps + 1):
        suivis = comp.actif_reve & comp.actif_vrai & ~comp.diverge
        grace = ~suivis & (derniere == t - 1) & comp.en_cours  # un pas de plus, pour la tolérance d'un pas
        if not (suivis | grace).any():
            break
        logits = joueur.logits(to_unit(torch.from_numpy(comp.reve).to(device).permute(0, 3, 1, 2)))
        probas = logits.double().softmax(-1).cpu().numpy()
        actions = np.array([rng.choice(len(q), p=q / q.sum()) for rng, q in zip(rngs, probas, strict=True)])
        pas = comp.step(actions)
        for i in np.flatnonzero(pas.comparable | grace):
            p = parties[i]
            tampons[i].append((pas.reve[i], pas.vrai[i]))
            if pas.recompense_reve[i] > 0:
                p.points_reve.append(t)
            if pas.recompense_vraie[i] > 0:
                p.points_vrais.append(t)
            if pas.fin_reve[i]:
                p.fin_reve.append(t)
            if pas.fin_vraie[i]:
                p.fin_vraie.append(t)
            if not pas.comparable[i]:
                continue  # pas de grâce : il ne sert qu'à apparier, à un pas près, les événements d'avant
            p.pas_comparables += 1
            derniere[i] = t
            if pas.recompense_reve[i] > 0 and pas.recompense_vraie[i] <= 0:
                en_attente.append((i, t, "point_invente"))
            if pas.fin_vraie[i] and not pas.fin_reve[i]:
                en_attente.append((i, t, "mort_oubliee"))
        prets = [e for e in en_attente if e[1] + apres <= t or derniere[e[0]] < t]
        en_attente = [e for e in en_attente if e not in prets]
        for i, te, nature in prets:
            confirmer(i, te, nature)
    for i, te, nature in en_attente:
        confirmer(i, te, nature)

    totaux = {"pas_comparables": sum(p.pas_comparables for p in parties)}
    for cle, (reve_, vrai_) in {"points": ("points_reve", "points_vrais"), "fins": ("fin_reve", "fin_vraie")}.items():
        c = [apparier(getattr(p, reve_), getattr(p, vrai_)) for p in parties]
        totaux[cle] = {
            "vrais": sum(len(getattr(p, vrai_)) for p in parties),
            "reves": sum(len(getattr(p, reve_)) for p in parties),
            "concordants": sum(x[0] for x in c),
            "inventes": sum(len(x[1]) for x in c),
            "manques": sum(len(x[2]) for x in c),
        }
    totaux["parties"] = len(graines)
    totaux["divergences"] = int(comp.diverge.sum())
    return {"totaux": totaux, "clips": clips}


def planche_clip(clip: dict[str, Any]) -> list[np.ndarray]:
    """Images d'un GIF rêve | vrai jeu, séparées par une bande grise."""
    bande = np.full((64, 2, 3), 128, np.uint8)
    return [np.concatenate([r, bande, v], axis=1) for r, v in clip["images"]]
