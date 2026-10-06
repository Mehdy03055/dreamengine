"""Le rêve et le vrai jeu côte à côte, avec les mêmes touches (§6.5, §6.7).

`Comparaison` fait avancer ensemble un lot de parties : chaque vraie partie et son rêve partent des
mêmes 4 vraies images (D-051) et reçoivent les mêmes touches. Les deux restent comparables jusqu'à la
fin de l'une ou l'autre, ou jusqu'au premier hasard tiré en cours de partie (Snake : la nouvelle
pomme, D-025) : après, ils peuvent légitimement diverger. À chaque pas, on note aussi si les deux
images sont encore les mêmes (synchronisées) : un désaccord entre images synchronisées est une erreur
du rêve sur ce pas, un désaccord après qu'elles se sont écartées relève de la dérive.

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
    synchro: np.ndarray  # (B,) booléen : les deux images étaient encore les mêmes avant ce pas


ECART_PIXEL = 64  # au-delà, sur l'un des canaux, un pixel rêvé diffère du vrai
PIXELS_TOLERES = 3  # au-delà, les images ne sont plus synchronisées (une balle décalée : 8 pixels)


def depart_commun(env: DreamGame, graine: int, pas: int = 3) -> np.ndarray:
    """Les 4 premières vraies images d'une partie, la touche « rien » jouée entre elles (D-051).

    Une seule image ne montre pas tout l'état du jeu (Breakout : le sens de la balle, tiré au hasard) ;
    4 images le montrent, comme le contexte du world model.
    """
    images = [env.reset(seed=graine)[0]]
    for _ in range(pas):
        obs, _, term, trunc, _ = env.step(0)
        if term or trunc:
            raise RuntimeError(f"la partie de graine {graine} finit avant la fin du départ commun")
        images.append(obs)
    return np.stack(images)


def nb_pixels_differents(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(B, H, W, 3) x 2 -> nombre de pixels qui diffèrent nettement, par image."""
    return (np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1) > ECART_PIXEL).sum((-1, -2))


class Comparaison:
    def __init__(self, dream, make_env: Callable[[], DreamGame], graines: list[int]) -> None:
        self.dream, self.graines = dream, list(graines)
        self.envs = [make_env() for _ in self.graines]
        self.hasard_sur_point = type(self.envs[0]).random_on_reward

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Part des mêmes 4 vraies images des deux côtés ; renvoie la dernière, rêvée et vraie (identiques)."""
        self.contexte = np.stack([depart_commun(env, g) for env, g in zip(self.envs, self.graines, strict=True)])
        n = len(self.graines)
        self.dream.reset(self.contexte, np.zeros((n, 3), dtype=np.int64))
        self.reve, self.vrai = self.contexte[:, -1].copy(), self.contexte[:, -1].copy()
        self.actif_reve, self.actif_vrai = np.ones(n, dtype=bool), np.ones(n, dtype=bool)
        self.diverge = np.zeros(n, dtype=bool)  # un hasard a été tiré : plus de comparaison possible
        self.synchro = np.ones(n, dtype=bool)  # images encore identiques
        self.score_reve, self.score_vrai = np.zeros(n), np.zeros(n)
        self.pas = 0
        return self.reve.copy(), self.vrai.copy()

    @property
    def en_cours(self) -> np.ndarray:
        return self.actif_reve | self.actif_vrai

    def step(self, actions) -> Pas:
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        comparable = self.actif_reve & self.actif_vrai & ~self.diverge
        synchro = self.synchro.copy()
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
        self.synchro &= ~comparable | (nb_pixels_differents(self.reve, self.vrai) <= PIXELS_TOLERES)
        self.actif_reve &= ~fin_reve
        if self.hasard_sur_point:
            self.diverge |= r_vrai > 0
        self.score_reve += r_reve
        self.score_vrai += r_vrai
        self.pas += 1
        return Pas(self.reve.copy(), self.vrai.copy(), r_reve, r_vrai, fin_reve, fin_vrai, comparable, synchro)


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
    synchro: dict[int, bool] = field(default_factory=dict)  # pas -> images synchronisées avant ce pas
    pas_comparables: int = 0
    pas_synchro: int = 0
    desynchro: int | None = None  # premier pas où les images se sont écartées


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
    """L'agent joue dans le rêve ; les mêmes touches sont rejouées dans le vrai jeu (§6.7, D-050).

    Sur les pas comparables, compte les points et fins de partie concordants, inventés par le rêve
    (exploits) et manqués par lui, à un pas près, en séparant ceux qui surviennent alors que les images
    sont encore synchronisées (erreurs du rêve sur ce pas) de ceux qui suivent un écart (dérive).
    Garde les images rêve | vrai jeu autour des premiers exploits synchronisés (`n_clips`) et de quelques
    exemples de dérive, de `avant` pas avant à `apres` pas après.
    """
    comp = Comparaison(dream, make_env, graines)
    reve, _ = comp.reset()
    joueur = Joueur(agent, memoire)
    joueur.debut(to_unit(torch.from_numpy(comp.contexte[:, :3]).to(device).permute(0, 1, 4, 2, 3)))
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
        synchro = p.synchro.get(t, False)
        limite = n_clips if synchro else min(3, n_clips)
        if garde and sum(c["synchro"] == synchro for c in clips) < limite:
            images = list(tampons[i])
            clips.append({"graine": graines[i], "pas": t, "nature": nature, "synchro": synchro, "images": images})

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
            p.synchro[t] = bool(pas.synchro[i])
            if not pas.comparable[i]:
                continue  # pas de grâce : il ne sert qu'à apparier, à un pas près, les événements d'avant
            p.pas_comparables += 1
            p.pas_synchro += bool(pas.synchro[i])
            if not pas.synchro[i] and p.desynchro is None:
                p.desynchro = t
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

    desynchros = [p.desynchro for p in parties if p.desynchro is not None]
    totaux = {
        "pas_comparables": sum(p.pas_comparables for p in parties),
        "pas_synchro": sum(p.pas_synchro for p in parties),
        "parties_desynchronisees": len(desynchros),
        "pas_avant_desynchro_mediane": float(np.median(desynchros)) if desynchros else None,
    }
    for cle, (reve_, vrai_) in {"points": ("points_reve", "points_vrais"), "fins": ("fin_reve", "fin_vraie")}.items():
        c = [(p, *apparier(getattr(p, reve_), getattr(p, vrai_))) for p in parties]
        totaux[cle] = {
            "vrais": sum(len(getattr(p, vrai_)) for p in parties),
            "reves": sum(len(getattr(p, reve_)) for p in parties),
            "concordants": sum(x[1] for x in c),
            "inventes": sum(len(x[2]) for x in c),
            "manques": sum(len(x[3]) for x in c),
            "inventes_synchro": sum(sum(p.synchro.get(u, False) for u in inv) for p, _, inv, _ in c),
            "manques_synchro": sum(sum(p.synchro.get(u, False) for u in man) for p, _, _, man in c),
        }
    totaux["parties"] = len(graines)
    totaux["divergences"] = int(comp.diverge.sum())
    return {"totaux": totaux, "clips": clips}


def planche_clip(clip: dict[str, Any]) -> list[np.ndarray]:
    """Images d'un GIF rêve | vrai jeu, séparées par une bande grise."""
    bande = np.full((64, 2, 3), 128, np.uint8)
    return [np.concatenate([r, bande, v], axis=1) for r, v in clip["images"]]


def planche_demo(
    reve: np.ndarray, vrai: np.ndarray, score_reve: float, score_vrai: float, echelle: int = 4
) -> np.ndarray:
    """Une image de démo `dream compare` : rêve | vrai jeu agrandis, avec leurs scores au-dessus."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    # Police DejaVu, fournie avec matplotlib : elle a les accents, contrairement à la police par défaut de Pillow.
    police = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 15)
    cote, bande, titre = 64 * echelle, 8, 28
    toile = Image.new("RGB", (2 * cote + bande, cote + titre), (18, 18, 17))
    for k, (image, nom, score) in enumerate(((reve, "Rêve", score_reve), (vrai, "Vrai jeu", score_vrai))):
        x = k * (cote + bande)
        toile.paste(Image.fromarray(image).resize((cote, cote), Image.NEAREST), (x, titre))
        ImageDraw.Draw(toile).text((x + 6, 5), f"{nom} : {score:+.0f}", fill=(242, 241, 236), font=police)
    return np.array(toile)


def enregistrer_demo(session, pas: int) -> list[np.ndarray]:
    """Joue `pas` pas d'une `CompareSession` (agent ou touche « rien ») et renvoie les images de la démo."""
    reve, vrai = session.reset()
    images = [planche_demo(reve, vrai, 0, 0)]
    for _ in range(pas):
        reve, vrai = session.step(0)
        etat = session.etat()
        images.append(planche_demo(reve, vrai, etat["score_reve"], etat["score_vrai"]))
        if etat["fin"]:
            break
    return images
