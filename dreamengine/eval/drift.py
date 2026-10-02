"""Dérive du world model : le rêve reste-t-il cohérent en rêvant à partir de ses propres images ? (§6.4)

Trois familles de mesures, sur des rollouts qui rejouent les actions de vrais épisodes de validation :
- comparaison au vrai jeu (MSE, SSIM), seulement jusqu'à la première récompense non nulle : au-delà,
  le jeu redevient aléatoire (nouvelle pomme) et rêve et réalité divergent légitimement (D-025) ;
- écart des pixels à la palette du jeu : un rêve flou ou « baveux » s'en éloigne ;
- validité de la structure lue sur l'image, fournie par chaque jeu (`frame_is_valid`).
Le niveau de bruit de contexte utilisé en rêve est choisi sur ces courbes (D-027).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dreamengine.config import Config
from dreamengine.data.dataset import TransitionDataset
from dreamengine.games.base import DreamGame
from dreamengine.world_model.diffusion import sample, to_uint8, to_unit
from dreamengine.world_model.dream import DreamEnv, replay

BITS = 6  # précision de la table de distances à la palette (6 bits par canal)


# --- mesures image par image ---------------------------------------------------------------


def palette_from_frames(frames: np.ndarray, max_colors: int = 1024) -> np.ndarray:
    """Couleurs des vraies images, de la plus fréquente à la plus rare (au plus `max_colors`)."""
    couleurs, comptes = np.unique(frames.reshape(-1, 3), axis=0, return_counts=True)
    return couleurs[np.argsort(-comptes)[:max_colors]]


class PaletteError:
    """Écart moyen des pixels d'une image à la couleur la plus proche de la palette, dans [0, √3].

    Une table précalculée donne, pour chaque case de 4x4x4 niveaux RGB, la distance à la palette :
    une couleur de la palette (et ses voisines à moins de 3 niveaux) a un écart nul.
    """

    def __init__(self, palette: np.ndarray) -> None:
        pal = torch.as_tensor(palette, dtype=torch.float32)
        pas = 2 ** (8 - BITS)
        bas = torch.cartesian_prod(*[torch.arange(0, 256, pas, dtype=torch.float32)] * 3)
        table = torch.empty(len(bas))
        for k in range(0, len(bas), 4096):
            lo = bas[k : k + 4096, None, :]
            ecart = torch.clamp(lo - pal, min=0) + torch.clamp(pal - (lo + pas - 1), min=0)
            table[k : k + 4096] = ecart.norm(dim=-1).min(dim=1).values / 255
        self.table = table.numpy()

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        q = (frames >> (8 - BITS)).astype(np.int64)
        idx = (q[..., 0] << (2 * BITS)) | (q[..., 1] << BITS) | q[..., 2]
        return self.table[idx].mean(axis=(-2, -1))


def ssim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """SSIM moyen par image (fenêtre gaussienne 11x11, σ = 1,5) ; a et b (..., H, W, 3) uint8."""
    forme = a.shape[:-3]
    x = torch.from_numpy(a.reshape(-1, *a.shape[-3:])).permute(0, 3, 1, 2).float() / 255
    y = torch.from_numpy(b.reshape(-1, *b.shape[-3:])).permute(0, 3, 1, 2).float() / 255
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5**2))
    w = (g[:, None] * g[None, :] / g.sum() ** 2).expand(3, 1, 11, 11)

    def flou(z):
        return F.conv2d(z, w, groups=3)

    mx, my = flou(x), flou(y)
    vx, vy, cxy = flou(x * x) - mx**2, flou(y * y) - my**2, flou(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    carte = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return carte.mean(dim=(1, 2, 3)).numpy().reshape(forme)


# --- rollouts ------------------------------------------------------------------------------


def select_windows(val: TransitionDataset, horizon: int, n: int) -> dict[str, np.ndarray]:
    """Jusqu'à n fenêtres de 4 + horizon images prises dans les épisodes de validation assez longs.

    Une fenêtre par épisode d'abord, puis d'autres départs dans les plus longs, pour varier les situations.
    """
    longueurs = np.bincount(val.sample_episode, minlength=len(val.frame_start))
    besoin = 3 + horizon
    departs_par_episode = [
        [(int(e), s) for s in range(0, int(longueurs[e]) - besoin + 1, horizon)]
        for e in np.flatnonzero(longueurs >= besoin)
    ]
    fenetres = []
    for rang in range(max((len(d) for d in departs_par_episode), default=0)):
        fenetres += [d[rang] for d in departs_par_episode if rang < len(d)]
    fenetres = fenetres[:n]
    if not fenetres:
        raise ValueError(f"aucun épisode de validation n'a {besoin} transitions : réduire drift.horizon")
    frames = np.stack([val.frames[val.frame_start[e] + s : val.frame_start[e] + s + 4 + horizon] for e, s in fenetres])
    sl = [slice(val.trans_start[e] + s, val.trans_start[e] + s + besoin) for e, s in fenetres]
    return {
        "frames": frames,
        "actions": np.stack([val.actions[x] for x in sl]).astype(np.int64),
        "rewards": np.stack([val.rewards[x] for x in sl]),
    }


def premier_evenement(rewards: np.ndarray) -> np.ndarray:
    """Premier pas t (image rêvée 4 + t) issu d'une récompense non nulle, pour chaque fenêtre ; horizon sinon."""
    apres_contexte = rewards[:, 3:] != 0
    return np.where(apres_contexte.any(1), apres_contexte.argmax(1), apres_contexte.shape[1])


def rollout_metrics(env: DreamEnv, w: dict[str, np.ndarray], horizon: int, game: type[DreamGame], pal) -> dict:
    reve = replay(env, w["frames"], w["actions"], horizon)
    vrai = w["frames"][:, 4 : 4 + horizon]
    avant_evenement = np.arange(horizon)[None, :] < premier_evenement(w["rewards"])[:, None]
    valide = np.array([[game.frame_is_valid(img) for img in r] for r in reve], dtype=object)
    return {
        "reve": reve,
        "mse": np.where(avant_evenement, (((reve.astype(float) - vrai) / 255) ** 2).mean(axis=(2, 3, 4)), np.nan),
        "ssim": np.where(avant_evenement, ssim(reve, vrai), np.nan),
        "palette": pal(reve),
        "valide": None if valide[0, 0] is None else valide.astype(float),
    }


def _courbes(m: dict) -> dict[str, list[float | None]]:
    def moyenne(x):
        if x is None:
            return None
        with np.errstate(all="ignore"):
            c = np.nanmean(x, axis=0) if np.isnan(x).any() else x.mean(axis=0)
        return [None if np.isnan(v) else float(v) for v in c]

    return {k: moyenne(m[k]) for k in ("mse", "ssim", "palette", "valide")}


@torch.no_grad()
def one_step_metrics(env: DreamEnv, val: TransitionDataset, n: int, seed: int = 0) -> dict[str, float]:
    """Erreur à 1 pas : image générée à partir du vrai contexte, comparée à la vraie image suivante."""
    idx = np.random.default_rng(seed).choice(len(val), size=min(n, len(val)), replace=False)
    mses, ssims = [], []
    for k in range(0, len(idx), 64):
        lot = torch.utils.data.default_collate([val[int(i)] for i in idx[k : k + 64]])
        ctx = to_unit(lot["obs"].to(env.device))
        gen = to_uint8(
            sample(env.denoiser, ctx, lot["actions"].to(env.device), env.ctx_noise, env.sampling_steps, env.churn)
        )
        gen = gen.permute(0, 2, 3, 1).cpu().numpy()
        vrai = lot["next_obs"].permute(0, 2, 3, 1).numpy()
        mses.append((((gen.astype(float) - vrai) / 255) ** 2).mean(axis=(1, 2, 3)))
        ssims.append(ssim(gen, vrai))
    return {"mse": float(np.concatenate(mses).mean()), "ssim": float(np.concatenate(ssims).mean())}


# --- réglage de l'échantillonneur (D-033) --------------------------------------------------


@torch.no_grad()
def _validite_a_un_pas(env: DreamEnv, val: TransitionDataset, idx: np.ndarray, game: type[DreamGame]) -> float:
    valides = []
    for k in range(0, len(idx), 64):
        lot = torch.utils.data.default_collate([val[int(i)] for i in idx[k : k + 64]])
        ctx = to_unit(lot["obs"].to(env.device))
        gen = sample(env.denoiser, ctx, lot["actions"].to(env.device), 0.0, env.sampling_steps, env.churn)
        valides += [game.frame_is_valid(img) for img in to_uint8(gen).permute(0, 2, 3, 1).cpu().numpy()]
    return float(np.mean(valides))


@torch.no_grad()
def mesurer_fps(env: DreamEnv, w: dict[str, np.ndarray], n: int = 40) -> float:
    """Images/s en conditions de jeu : un seul rêve, modèle récompense/fin compris."""
    import time

    actions = w["actions"][:1, 3:]  # rejouées en boucle si la fenêtre est plus courte que la mesure
    env.reset(w["frames"][:1, :4], w["actions"][:1, :3])
    for t in range(5):  # échauffement (et compilation éventuelle)
        env.step(actions[:, t % actions.shape[1]])
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    debut = time.perf_counter()
    for t in range(n):
        env.step(actions[:, t % actions.shape[1]])
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    return n / (time.perf_counter() - debut)


def compare_samplers(env, val, w, game, cfg: Config, log=print) -> dict[str, Any]:
    """Compare nombre de pas et hasard de l'échantillonneur sur ce qui est imprévisible : l'image qui suit un
    événement rare (nouvelle pomme, brique cassée). Retient le plus fiable parmi ceux assez rapides."""
    d = cfg.drift
    rng = np.random.default_rng(0)
    rewards = val.rewards[val.trans_start[val.sample_episode] + val.sample_t]
    evenements = np.flatnonzero(rewards != 0)
    idx_ev = rng.choice(evenements, size=min(d.sampler_events, len(evenements)), replace=False)
    idx_tous = rng.choice(len(val), size=min(d.sampler_events, len(val)), replace=False)
    lignes = []
    for steps in d.sampler_steps:
        for churn in d.sampler_churn:
            env.sampling_steps, env.churn, env.ctx_noise = steps, churn, 0.0
            torch.manual_seed(0)
            ligne = {"steps": steps, "churn": churn}
            if game.frame_is_valid(w["frames"][0, 0]) is not None:
                ligne["valide_evenement"] = _validite_a_un_pas(env, val, idx_ev, game) if len(idx_ev) else None
                ligne["valide_tous"] = _validite_a_un_pas(env, val, idx_tous, game)
            ligne["fps"] = mesurer_fps(env, w)
            lignes.append(ligne)
            log(
                f"  {steps} pas, γ {churn} : images valides après un événement "
                f"{_pct(ligne.get('valide_evenement'))}, en général {_pct(ligne.get('valide_tous'))}, "
                f"{ligne['fps']:.0f} images/s"
            )
    assez_rapides = [lg for lg in lignes if lg["fps"] >= d.min_fps]
    candidats = assez_rapides or lignes

    def score(lg):
        return (lg.get("valide_evenement") or 0.0, lg.get("valide_tous") or 0.0, -lg["steps"], -lg["churn"])

    choix = max(candidats, key=score)
    return {"lignes": lignes, "choix": choix, "fps_suffisant": bool(assez_rapides)}


# --- évaluation complète -------------------------------------------------------------------


def verdict(courbes: dict, cfg: Config) -> dict[str, Any]:
    """Critère de cohérence de D-025 au dernier pas."""
    d = cfg.drift
    pal = courbes["palette"]
    seuil_palette = max(d.max_palette_ratio * pal[0], d.palette_floor)
    ok_palette = pal[-1] <= seuil_palette
    valide = courbes["valide"]
    ok_structure = valide is None or valide[-1] >= d.min_validity
    return {
        "coherent": bool(ok_palette and ok_structure),
        "validite_finale": None if valide is None else valide[-1],
        "palette_finale": pal[-1],
        "seuil_palette": seuil_palette,
    }


def evaluate_drift(
    cfg: Config,
    game: type[DreamGame],
    cache: Path,
    run_dir: Path,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Mesure la dérive pour chaque niveau de bruit de contexte, retient le meilleur et écrit le rapport."""
    d = cfg.drift
    val = TransitionDataset(cache, "val")
    train = TransitionDataset(cache, "train")
    tirage = np.random.default_rng(0).choice(len(train.frames), size=min(5000, len(train.frames)), replace=False)
    pal = PaletteError(palette_from_frames(np.asarray(train.frames[np.sort(tirage)])))
    w = select_windows(val, d.horizon, d.rollouts)
    horizon = w["frames"].shape[1] - 4
    log(f"Dérive : {len(w['frames'])} rollouts de {horizon} pas, niveaux de bruit de contexte {d.ctx_noise_levels}.")
    reference = {
        "palette": float(pal(w["frames"][:, 4:]).mean()),
        "valide": None
        if game.frame_is_valid(w["frames"][0, 0]) is None
        else float(np.mean([game.frame_is_valid(img) for f in w["frames"] for img in f[4:]])),
    }

    env = DreamEnv.from_run(run_dir, device, compile=True)
    log("Réglage de l'échantillonneur (pas de nettoyage, hasard) :")
    echantillonneur = compare_samplers(env, val, w, game, cfg, log)
    choix = echantillonneur["choix"]
    env.sampling_steps, env.churn = choix["steps"], choix["churn"]
    log(f"Retenu : {choix['steps']} pas, γ {choix['churn']}" + ("" if echantillonneur["fps_suffisant"] else
        f" (ATTENTION : aucun réglage n'atteint {cfg.drift.min_fps:.0f} images/s)"))  # fmt: skip
    resultats, reves = {}, {}
    for niveau in d.ctx_noise_levels:
        env.ctx_noise = niveau
        torch.manual_seed(0)
        m = rollout_metrics(env, w, horizon, game, pal)
        courbes = _courbes(m)
        resultats[niveau] = {"courbes": courbes, "verdict": verdict(courbes, cfg)}
        reves[niveau] = m["reve"]
        v = resultats[niveau]["verdict"]
        log(
            f"  bruit {niveau:.2f} : validité finale {_pct(v['validite_finale'])}, "
            f"écart à la palette {courbes['palette'][0]:.4f} -> {courbes['palette'][-1]:.4f}"
        )

    def score(niveau):
        v = resultats[niveau]["verdict"]
        return (v["validite_finale"] if v["validite_finale"] is not None else 0.0, -v["palette_finale"])

    meilleur = max(d.ctx_noise_levels, key=score)
    env.ctx_noise = meilleur
    torch.manual_seed(0)
    un_pas = one_step_metrics(env, val, d.one_step)
    synthese = {
        "ctx_noise": meilleur,
        "sampling_steps": choix["steps"],
        "churn": choix["churn"],
        "echantillonneur": echantillonneur,
        "horizon": horizon,
        "rollouts": len(w["frames"]),
        "un_pas": un_pas,
        "reference_vraies_images": reference,
        "niveaux": {str(k): v for k, v in resultats.items()},
        "verdict": resultats[meilleur]["verdict"],
    }
    out = run_dir / "world_model"
    reglages = {"ctx_noise": meilleur, "sampling_steps": choix["steps"], "churn": choix["churn"]}
    (out / "dream.json").write_text(json.dumps(reglages, indent=1))
    (out / "drift.json").write_text(json.dumps(synthese, indent=1))
    from dreamengine.eval.drift_report import write_report

    write_report(synthese, w, reves[meilleur], cfg, game.game_name, run_dir)
    log(f"Bruit de contexte retenu : {meilleur}. Rapport : {out / 'drift.md'}")
    return synthese


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"
