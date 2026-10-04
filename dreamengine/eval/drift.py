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
import warnings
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
        with warnings.catch_warnings():  # colonnes entièrement vides après la 1re récompense : voulu (D-025)
            warnings.simplefilter("ignore", RuntimeWarning)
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
def _validite_a_un_pas(env: DreamEnv, val: TransitionDataset, idx: np.ndarray, game, steps: int) -> float:
    valides = []
    for k in range(0, len(idx), 64):
        lot = torch.utils.data.default_collate([val[int(i)] for i in idx[k : k + 64]])
        ctx = to_unit(lot["obs"].to(env.device))
        gen = sample(env.denoiser, ctx, lot["actions"].to(env.device), 0.0, steps, env.churn)
        valides += [game.frame_is_valid(img) for img in to_uint8(gen).permute(0, 2, 3, 1).cpu().numpy()]
    return float(np.mean(valides))


@torch.no_grad()
def mesurer_fps(env: DreamEnv, w: dict[str, np.ndarray], n: int = 100) -> float:
    """Images/s moyennes en conditions de jeu : un seul rêve qui rejoue de vraies actions (donc mange de
    vraies pommes, ce qui déclenche les passes supplémentaires), modèle récompense/fin compris."""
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


def _plus_petit_suffisant(lignes: list[dict], seuil: float) -> dict:
    """Le réglage le moins coûteux qui atteint le seuil ; à défaut, le plus fiable."""
    assez = [lg for lg in lignes if lg["valide"] is not None and lg["valide"] >= seuil]
    if assez:
        return min(assez, key=lambda lg: lg["steps"])
    return max(lignes, key=lambda lg: (lg["valide"] or 0.0, -lg["steps"]))


def compare_samplers(env, val, w, game, cfg: Config, log=print) -> dict[str, Any]:
    """Passes adaptatives (D-034) : peu de passes pour les images prévisibles, beaucoup après un événement
    rare (nouvelle pomme), là où le jeu tire du hasard. Chaque nombre de passes est jugé sur les images
    qu'il aura à produire, puis la vitesse moyenne du couple retenu est mesurée en conditions de jeu."""
    d = cfg.drift
    rng = np.random.default_rng(0)
    rewards = val.rewards[val.trans_start[val.sample_episode] + val.sample_t]
    evenements, ordinaires = np.flatnonzero(rewards != 0), np.flatnonzero(rewards == 0)
    idx_ev = rng.choice(evenements, size=min(d.sampler_events, len(evenements)), replace=False)
    idx_ord = rng.choice(ordinaires, size=min(d.sampler_events, len(ordinaires)), replace=False)
    a_structure = game.frame_is_valid(w["frames"][0, 0]) is not None

    def valide(idx, steps):
        if not a_structure or len(idx) == 0:
            return None
        torch.manual_seed(0)
        return _validite_a_un_pas(env, val, idx, game, steps)

    ordinaire = [{"steps": n, "valide": valide(idx_ord, n)} for n in d.sampler_steps]
    for lg in ordinaire:
        log(f"  {lg['steps']} passes, images ordinaires : {_pct(lg['valide'])} valides")
    evenement = [{"steps": n, "valide": valide(idx_ev, n)} for n in d.sampler_event_steps]
    for lg in evenement:
        log(f"  {lg['steps']} passes, images après un événement rare : {_pct(lg['valide'])} valides")
    if a_structure:
        base = _plus_petit_suffisant(ordinaire, d.min_base_validity)
        apres = _plus_petit_suffisant(evenement, d.min_event_validity)
    else:  # sans lecture de structure : le moins coûteux pour l'ordinaire, le plus sûr après un événement
        base, apres = min(ordinaire, key=lambda lg: lg["steps"]), max(evenement, key=lambda lg: lg["steps"])
    env.sampling_steps, env.event_steps, env.ctx_noise = base["steps"], apres["steps"], 0.0
    fps = mesurer_fps(env, w)
    log(f"  Retenu : {base['steps']} passes, {apres['steps']} après un événement rare : {fps:.0f} images/s en jeu")
    choix = {"steps": base["steps"], "event_steps": apres["steps"]}
    return {
        "ordinaire": ordinaire,
        "evenement": evenement,
        "choix": choix,
        "fps": fps,
        "fps_suffisant": fps >= d.min_fps,
    }


# --- le hasard du rêve (D-035) --------------------------------------------------------------


def _regions(issues: np.ndarray, grille: tuple[int, int], decoupe: int = 4) -> np.ndarray:
    """Regroupe les cases en decoupe x decoupe zones de l'écran (assez de tirages par zone pour comparer)."""
    h, w = grille
    r, c = issues // w, issues % w
    return (r * decoupe // h) * decoupe + c * decoupe // w


def distance_de_variation_totale(a: np.ndarray, b: np.ndarray, n: int) -> float:
    pa, pb = np.bincount(a, minlength=n) / len(a), np.bincount(b, minlength=n) / len(b)
    return float(0.5 * np.abs(pa - pb).sum())


def test_de_permutation(a: np.ndarray, b: np.ndarray, n: int, permutations: int, seed: int = 0) -> tuple[float, float]:
    """Écart entre deux échantillons et probabilité d'un écart au moins aussi grand si la distribution est la même."""
    observe = distance_de_variation_totale(a, b, n)
    rng, tous = np.random.default_rng(seed), np.concatenate([a, b])
    plus_grands = 0
    for _ in range(permutations):
        melange = rng.permutation(tous)
        plus_grands += distance_de_variation_totale(melange[: len(a)], melange[len(a) :], n) >= observe
    return observe, (plus_grands + 1) / (permutations + 1)


@torch.no_grad()
def compare_hasard(env: DreamEnv, val: TransitionDataset, game: type[DreamGame], cfg: Config, log=print):
    """Le rêve tire-t-il son hasard comme le vrai jeu ? Sur les mêmes contextes (juste après un point marqué),
    compare où le vrai jeu et le rêve placent l'élément aléatoire (Snake : la nouvelle pomme)."""
    if game.random_outcome_grid is None:
        return None
    d = cfg.drift
    ids = val.trans_start[val.sample_episode] + val.sample_t
    candidats = np.flatnonzero((val.rewards[ids] != 0) & ~val.terminated[ids])
    if len(candidats) == 0:
        return None
    idx = np.random.default_rng(1).choice(candidats, size=min(d.random_events, len(candidats)), replace=False)
    vrais, reves = [], []
    torch.manual_seed(1)
    for k in range(0, len(idx), 64):
        lot = torch.utils.data.default_collate([val[int(i)] for i in idx[k : k + 64]])
        ctx = to_unit(lot["obs"].to(env.device))
        steps = env.event_steps or env.sampling_steps
        gen = sample(env.denoiser, ctx, lot["actions"].to(env.device), env.ctx_noise, steps, env.churn)
        reves += [game.random_outcome(img) for img in to_uint8(gen).permute(0, 2, 3, 1).cpu().numpy()]
        vrais += [game.random_outcome(img) for img in lot["next_obs"].permute(0, 2, 3, 1).numpy()]
    paires = [(v, r) for v, r in zip(vrais, reves, strict=True) if v is not None and r is not None]
    if len(paires) < 20:
        return None
    vrai, reve = (np.array(x) for x in zip(*paires, strict=True))
    grille = game.random_outcome_grid
    ecart, p_valeur = test_de_permutation(_regions(vrai, grille), _regions(reve, grille), 16, d.permutations)
    log(f"Hasard du rêve : {len(paires)} tirages, écart aux vrais tirages {ecart:.3f}, p = {p_valeur:.3f}")
    n_cases = grille[0] * grille[1]
    return {
        "tirages": len(paires),
        "illisibles": len(idx) - len(paires),
        "ecart": ecart,
        "p_valeur": p_valeur,
        "grille": list(grille),
        "vrai": np.bincount(vrai, minlength=n_cases).tolist(),
        "reve": np.bincount(reve, minlength=n_cases).tolist(),
    }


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
    log("Réglage de l'échantillonneur (passes de nettoyage, D-034) :")
    echantillonneur = compare_samplers(env, val, w, game, cfg, log)
    choix = echantillonneur["choix"]
    env.sampling_steps, env.event_steps = choix["steps"], choix["event_steps"]
    if not echantillonneur["fps_suffisant"]:
        log(f"ATTENTION : {echantillonneur['fps']:.0f} images/s, sous les {cfg.drift.min_fps:.0f} visées.")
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
    hasard = compare_hasard(env, val, game, cfg, log)
    synthese = {
        "ctx_noise": meilleur,
        "sampling_steps": choix["steps"],
        "event_steps": choix["event_steps"],
        "echantillonneur": echantillonneur,
        "hasard": hasard,
        "horizon": horizon,
        "rollouts": len(w["frames"]),
        "un_pas": un_pas,
        "reference_vraies_images": reference,
        "niveaux": {str(k): v for k, v in resultats.items()},
        "verdict": resultats[meilleur]["verdict"],
    }
    out = run_dir / "world_model"
    reglages = {"ctx_noise": meilleur, "sampling_steps": choix["steps"], "event_steps": choix["event_steps"]}
    (out / "dream.json").write_text(json.dumps(reglages, indent=1))
    (out / "drift.json").write_text(json.dumps(synthese, indent=1))
    from dreamengine.eval.drift_report import write_report

    write_report(synthese, w, reves[meilleur], cfg, game.game_name, run_dir)
    log(f"Bruit de contexte retenu : {meilleur}. Rapport : {out / 'drift.md'}")
    return synthese


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"
