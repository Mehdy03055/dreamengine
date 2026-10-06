"""`dream eval` : l'agent du rêve face au vrai jeu (§6.7).

Trois politiques jouent les mêmes 100 parties à graines fixes, distinctes de celles de la collecte :
aléatoire, heuristique (« scriptée ») et l'agent entraîné dans le rêve, qui tire ses touches au sort
selon ses probabilités (D-036). Pour chacune : moyenne, écart-type et intervalle de confiance à 95 %
par bootstrap. Le même agent joue aussi les mêmes parties dans le rêve, depuis les mêmes premières
images, pour mesurer l'écart entre score rêvé et score réel. Enfin, chaque checkpoint gardé pendant
l'apprentissage est évalué dans le vrai jeu : la courbe d'apprentissage réelle, mesurée après coup.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dreamengine.agent.actor_critic import ActorCritic, Joueur
from dreamengine.agent.train import GARDES, MEILLEUR, load_agent
from dreamengine.config import Config
from dreamengine.data.storage import EpisodeIndex
from dreamengine.games.base import DreamGame
from dreamengine.world_model.diffusion import to_unit
from dreamengine.world_model.train import CHECKPOINT

POLITIQUES = ("aleatoire", "heuristique", "agent")


def graines_d_evaluation(n: int, base: int, interdites: set[int]) -> list[int]:
    """n graines consécutives à partir de `base`, en sautant celles de la collecte."""
    graines, g = [], base
    while len(graines) < n:
        if g not in interdites:
            graines.append(g)
        g += 1
    return graines


def bootstrap_ic(scores: np.ndarray, n_resamples: int, seed: int = 0, niveau: float = 0.95) -> tuple[float, float]:
    """Intervalle de confiance de la moyenne par bootstrap percentile, à graine fixée."""
    scores = np.asarray(scores, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(len(scores), size=(n_resamples, len(scores)))
    moyennes = scores[idx].mean(axis=1)
    alpha = (1 - niveau) / 2
    return float(np.quantile(moyennes, alpha)), float(np.quantile(moyennes, 1 - alpha))


def resume(scores, n_resamples: int, longueurs=None) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=np.float64)
    bas, haut = bootstrap_ic(scores, n_resamples)
    r = {
        "moyenne": float(scores.mean()),
        "ecart_type": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
        "ic_bas": bas,
        "ic_haut": haut,
        "min": float(scores.min()),
        "max": float(scores.max()),
        "parties": len(scores),
        "scores": scores.tolist(),
    }
    if longueurs is not None:
        r["longueur_moyenne"] = float(np.mean(longueurs))
    return r


def jouer_politique(make_env: Callable[[], DreamGame], politique: str, graines: list[int]) -> tuple[list, list]:
    """Parties de la politique aléatoire ou heuristique ; renvoie scores et longueurs."""
    scores, longueurs = [], []
    env = make_env()
    for g in graines:
        env.reset(seed=g)
        rng = np.random.default_rng([g, 1])
        score, n, fini = 0.0, 0, False
        while not fini:
            if politique == "aleatoire":
                a = int(rng.integers(env.action_space.n))
            elif politique == "heuristique":
                a = env.heuristic_action()
            else:
                raise ValueError(f"politique inconnue : {politique}")
            _, r, term, trunc, _ = env.step(a)
            score, n, fini = score + r, n + 1, term or trunc
        scores.append(score)
        longueurs.append(n)
    return scores, longueurs


def _choisir(logits: torch.Tensor, rngs: list[np.random.Generator], greedy: bool) -> np.ndarray:
    """Une touche par partie : tirée au sort avec le générateur propre à la partie (D-036), ou la plus probable."""
    if greedy:
        return logits.argmax(-1).cpu().numpy()
    probas = logits.double().softmax(-1).cpu().numpy()
    return np.array([rng.choice(len(p), p=p / p.sum()) for rng, p in zip(rngs, probas, strict=True)])


@torch.no_grad()
def jouer_agent(
    agent: ActorCritic,
    make_env: Callable[[], DreamGame],
    graines: list[int],
    device: torch.device,
    greedy: bool = False,
    gif_steps: int = 0,
    memoire: int = 0,
    trajectoires: int = 0,
) -> tuple[list, list, np.ndarray | None] | tuple[list, list, np.ndarray | None, list[dict]]:
    """L'agent joue une partie par graine, toutes en parallèle ; renvoie scores, longueurs et les images
    des `gif_steps` premiers pas de la première partie. `memoire` : voir `Joueur` (D-044).
    Avec `trajectoires = k`, renvoie aussi les k premières parties complètes (images, touches, points, fins)."""
    envs = [make_env() for _ in graines]
    obs = np.stack([env.reset(seed=g)[0] for env, g in zip(envs, graines, strict=True)])
    rngs = [np.random.default_rng([g, 2]) for g in graines]
    joueur = Joueur(agent, memoire)
    joueur.debut(to_unit(torch.from_numpy(obs).to(device).permute(0, 3, 1, 2)))
    scores, longueurs = np.zeros(len(graines)), np.zeros(len(graines), dtype=int)
    actives = np.ones(len(graines), dtype=bool)
    images = [obs[0].copy()] if gif_steps else []
    trajectoires = min(trajectoires, len(graines))
    suivies = [{"images": [obs[i].copy()], "actions": [], "recompenses": [], "fins": []} for i in range(trajectoires)]
    while actives.any():
        x = to_unit(torch.from_numpy(obs).to(device).permute(0, 3, 1, 2))
        actions = _choisir(joueur.logits(x), rngs, greedy)
        for i in np.flatnonzero(actives):
            obs[i], r, term, trunc, _ = envs[i].step(int(actions[i]))
            scores[i] += r
            longueurs[i] += 1
            actives[i] = not (term or trunc)
            if i < trajectoires:
                for cle, v in zip(suivies[i], (obs[i].copy(), int(actions[i]), r, term), strict=True):
                    suivies[i][cle].append(v)
        if gif_steps and len(images) < gif_steps and longueurs[0] == len(images):
            images.append(obs[0].copy())
    sortie = scores.tolist(), longueurs.tolist(), np.stack(images) if gif_steps else None
    if not trajectoires:
        return sortie
    return *sortie, [{k: np.array(v) for k, v in s.items()} for s in suivies]


@torch.no_grad()
def jouer_agent_dans_le_reve(
    agent: ActorCritic,
    dream,
    departs: np.ndarray,
    graines: list[int],
    max_steps: int,
    memoire: int = 0,
    greedy: bool = False,
    garder: int = 0,
    fenetre: int = 300,
) -> tuple[list, list] | tuple[list, list, list[dict]]:
    """L'agent joue dans le rêve depuis les mêmes départs que le vrai jeu (D-041, D-051).

    departs (B, 4, H, W, 3) : les 4 premières vraies images de chaque partie (`depart_commun`). La partie
    s'arrête à la fin prédite ou à `max_steps` pas. Avec `garder = k`, renvoie aussi les `fenetre`
    dernières images rêvées des k parties qui ont rapporté le plus.
    """
    n = len(graines)
    dream.reset(departs, np.zeros((n, 3), dtype=np.int64))
    joueur = Joueur(agent, memoire)
    joueur.debut(dream.ctx[:, :3])
    obs = dream.ctx[:, -1]
    rngs = [np.random.default_rng([g, 2]) for g in graines]
    scores, longueurs = np.zeros(n), np.zeros(n, dtype=int)
    actives = np.ones(n, dtype=bool)
    tampons = [deque([departs[i, -1]], maxlen=fenetre) for i in range(n)] if garder else []
    for _ in range(max_steps):
        actions = _choisir(joueur.logits(obs), rngs, greedy)
        image, recompense, fin = dream.step(actions, actifs=actives.copy())
        if garder:
            images = image.cpu().numpy()
            for i in np.flatnonzero(actives):
                tampons[i].append(images[i])
        scores += recompense.cpu().numpy() * actives
        longueurs += actives
        actives &= ~fin.cpu().numpy()
        if not actives.any():
            break
        obs = to_unit(image.permute(0, 3, 1, 2))
    if not garder:
        return scores.tolist(), longueurs.tolist()
    meilleures = np.argsort(-scores, kind="stable")[:garder]
    extremes = [
        {"graine": graines[i], "score": float(scores[i]), "longueur": int(longueurs[i]), "images": list(tampons[i])}
        for i in meilleures
    ]
    return scores.tolist(), longueurs.tolist(), extremes


@torch.no_grad()
def erreurs_un_pas(dream, trajectoires: list[dict], lot: int = 256) -> dict[str, dict[str, int]]:
    """Pour chaque vraie transition, le rêve prédit le point et la fin à partir des 4 vraies images d'avant.

    Mesure l'erreur de prédiction là où l'agent joue réellement, sans dérive : fausses alertes (le rêve
    voit un point ou une fin que le vrai jeu ne donne pas) et oublis (l'inverse).
    """
    contextes, touches, actions, vrais_r, vrais_f = [], [], [], [], []
    for tr in trajectoires:
        for t in range(len(tr["actions"])):
            ks = np.arange(t - 3, t + 1)
            contextes.append(tr["images"][np.maximum(ks, 0)])  # début de partie : 1re image répétée (D-015)
            touches.append(np.where(ks[:-1] >= 0, tr["actions"][np.maximum(ks[:-1], 0)], 0))
            actions.append(tr["actions"][t])
            vrais_r.append(tr["recompenses"][t])
            vrais_f.append(tr["fins"][t])
    predits_r, predits_f = [], []
    for k in range(0, len(actions), lot):
        dream.reset(np.stack(contextes[k : k + lot]), np.stack(touches[k : k + lot]).astype(np.int64))
        _, r, f = dream.step(np.array(actions[k : k + lot]))
        predits_r.append(r.cpu().numpy())
        predits_f.append(f.cpu().numpy())
    if not actions:
        return {}
    pr, pf = np.concatenate(predits_r) > 0, np.concatenate(predits_f).astype(bool)
    vr, vf = np.array(vrais_r) > 0, np.array(vrais_f).astype(bool)

    def compter(p: np.ndarray, v: np.ndarray) -> dict[str, int]:
        return {"vrais": int(v.sum()), "concordants": int((p & v).sum()), "fausses_alertes": int((p & ~v).sum()),
                "oublis": int((~p & v).sum())}  # fmt: skip

    return {"transitions": len(actions), "points": compter(pr, vr), "fins": compter(pf, vf)}


_NOMS_POLITIQUE = {"tirage": "tirage au sort", "preferee": "touche préférée"}


def _nom_memoire(m: int) -> str:
    return "continue" if m == 0 else f"glissante de {m} images"


def checkpoints_gardes(agent_dir: Path) -> list[Path]:
    """Checkpoints gardés pendant l'apprentissage, plus le dernier s'il n'en fait pas partie."""
    gardes = sorted((agent_dir / GARDES).glob("agent_*.pt"))
    return [c for c in [*gardes, agent_dir / CHECKPOINT] if c.exists()]  # poids téléchargés : pas de courbe


def evaluate_agent(
    cfg: Config, run_dir: Path, device: torch.device, log: Callable[[str], None] = print, dream=None
) -> dict[str, Any]:
    """Évalue les trois politiques dans le vrai jeu ; écrit `runs/<jeu>/eval/eval.json` et renvoie les résultats."""
    from dreamengine.games.registry import make

    e, run_dir = cfg.eval, Path(run_dir)
    out = run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)

    def make_env() -> DreamGame:
        return make(cfg.game.name, cfg.game.params)

    index = EpisodeIndex.load(run_dir / "data", cfg.game.name)
    graines = graines_d_evaluation(e.episodes, e.seed, {int(x["seed"]) for x in index.episodes})
    debut = time.time()
    res: dict[str, Any] = {"jeu": cfg.game.name, "graines": [graines[0], graines[-1]], "politiques": {}}

    for politique in ("aleatoire", "heuristique"):
        scores, longueurs = jouer_politique(make_env, politique, graines)
        res["politiques"][politique] = resume(scores, e.bootstrap, longueurs)
        log(f"{politique} : moyenne {np.mean(scores):+.2f} sur {len(scores)} parties")

    # Le meilleur agent selon les points imaginés, s'il a été gardé (D-045), sinon le dernier.
    meilleur = run_dir / "agent" / MEILLEUR
    agent, step = load_agent(meilleur if meilleur.exists() else run_dir / "agent" / CHECKPOINT, device)
    res["agent_maj"], res["agent_source"] = step, "meilleur" if meilleur.exists() else "dernier"
    log(f"agent évalué : {'le meilleur selon le rêve' if meilleur.exists() else 'le dernier'} ({step:,} mises à jour)")
    if dream is None:
        from dreamengine.world_model.dream import DreamEnv

        dream = DreamEnv.from_run(run_dir, device, compile=cfg.agent.compile)
    from dreamengine.eval.compare import depart_commun

    departs = np.stack([depart_commun(make_env(), g) for g in graines])  # mêmes 4 vraies images (D-051)
    max_steps = e.dream_max_steps or make_env().params.max_steps
    # Mémoire et politique (tirage ou touche préférée) choisies sur le score dans le rêve, jamais dans le
    # vrai jeu (D-044, D-048). Le tirage reste la politique officielle (D-036).
    reves: dict[tuple[str, int], dict[str, Any]] = {}
    extremes: dict[tuple[str, int], list[dict]] = {}
    for politique in ("tirage", "preferee"):
        for m in e.memories:
            sortie = jouer_agent_dans_le_reve(
                agent,
                dream,
                departs,
                graines,
                max_steps,
                memoire=m,
                greedy=politique == "preferee",
                garder=e.extreme_games,
            )
            sc, lg = sortie[:2]
            extremes[politique, m] = sortie[2] if e.extreme_games else []
            reves[politique, m] = resume(sc, e.bootstrap, lg)
            nom = f"{_NOMS_POLITIQUE[politique]}, mémoire {_nom_memoire(m)}"
            log(f"agent dans le rêve, {nom} : moyenne {np.mean(sc):+.2f}")
    memoire = max(e.memories, key=lambda m: reves["tirage", m]["moyenne"])
    memoire_pref = max(e.memories, key=lambda m: reves["preferee", m]["moyenne"])
    retenue = (
        "preferee" if reves["preferee", memoire_pref]["moyenne"] > reves["tirage", memoire]["moyenne"] else "tirage"
    )
    res["memoire"], res["memoire_preferee"], res["politique_retenue"] = memoire, memoire_pref, retenue
    res["reve_par_memoire"] = {str(m): reves["tirage", m] for m in e.memories}
    res["reves"] = [{"politique": po, "memoire": m} | r for (po, m), r in reves.items()]
    res["agent_dans_le_reve"] = reves["tirage", memoire]
    res["agent_dans_le_reve_preferee"] = reves["preferee", memoire_pref]
    m_retenue = memoire if retenue == "tirage" else memoire_pref
    log(f"retenu dans le rêve : {_NOMS_POLITIQUE[retenue]}, mémoire {_nom_memoire(m_retenue)}")

    scores, longueurs, images, parties = jouer_agent(
        agent, make_env, graines, device, gif_steps=e.gif_steps, memoire=memoire, trajectoires=e.one_step_games
    )
    res["politiques"]["agent"] = resume(scores, e.bootstrap, longueurs)
    res["gif_images"] = images
    log(f"agent ({step:,} mises à jour) : moyenne {np.mean(scores):+.2f} sur {len(scores)} parties")
    scores, longueurs, _ = jouer_agent(agent, make_env, graines, device, greedy=True, memoire=memoire_pref)
    res["agent_touche_preferee"] = resume(scores, e.bootstrap, longueurs)
    log(f"agent, touche préférée : moyenne {np.mean(scores):+.2f}")
    for cle, reve, vrai in (("ecart_reve_reel", "agent_dans_le_reve", None), ("ecart_reve_reel_preferee",
                            "agent_dans_le_reve_preferee", "agent_touche_preferee")):  # fmt: skip
        reel = res["politiques"]["agent"] if vrai is None else res[vrai]
        res[cle] = resume(np.array(res[reve]["scores"]) - np.array(reel["scores"]), e.bootstrap)  # appariés

    # Exploits du rêve (§6.7) : l'agent, avec sa politique officielle, joue dans le rêve et les mêmes touches
    # sont rejouées dans le vrai jeu ; puis le rêve prédit pas à pas les vraies parties de l'agent.
    from dreamengine.eval.compare import chercher_exploits, planche_clip
    from dreamengine.human import save_gif

    exploits = chercher_exploits(agent, dream, make_env, graines, max_steps, device, memoire, n_clips=e.exploit_clips)
    dossier = out / "exploits"
    for ancien in dossier.glob("*.gif"):
        ancien.unlink()
    for k, clip in enumerate(exploits["clips"]):
        etat = "synchro" if clip["synchro"] else "derive"
        clip["fichier"] = f"exploits/{k:02d}_{clip['nature']}_{etat}_graine{clip['graine']}_pas{clip['pas']}.gif"
        save_gif(planche_clip(clip), out / clip["fichier"], fps=4)
        del clip["images"]
    res["exploits"] = exploits
    for ancien in (out / "reve_extremes").glob("*.gif"):
        ancien.unlink()
    res["reve_extremes"] = []
    for k, partie in enumerate(extremes.get(("tirage", memoire), [])):
        fichier = f"reve_extremes/{k:02d}_graine{partie['graine']}_score{partie['score']:.0f}.gif"
        save_gif(partie.pop("images"), out / fichier, fps=10)
        res["reve_extremes"].append(partie | {"fichier": fichier})
    res["un_pas"] = erreurs_un_pas(dream, parties)
    tx = exploits["totaux"]
    log(
        f"exploits : {tx['points']['inventes_synchro']} points inventés et {tx['fins']['manques_synchro']} morts "
        f"oubliées, images encore synchronisées ({tx['pas_synchro']:,} pas sur {tx['pas_comparables']:,}) ; "
        f"après dérive : {tx['points']['inventes'] - tx['points']['inventes_synchro']} et "
        f"{tx['fins']['manques'] - tx['fins']['manques_synchro']}"
    )

    courbe = []
    for chemin in checkpoints_gardes(run_dir / "agent"):
        a, s = load_agent(chemin, device)
        if courbe and courbe[-1]["maj"] == s:
            continue
        sc, _, _ = jouer_agent(a, make_env, graines[: e.curve_episodes], device, memoire=memoire)
        courbe.append({"maj": s} | {k: v for k, v in resume(sc, e.bootstrap).items() if k != "scores"})
        log(f"courbe : {s:,} mises à jour, moyenne {np.mean(sc):+.2f} sur {len(sc)} parties")
    res["courbe"] = courbe

    pol = res["politiques"]
    res["verdict"] = {
        "ic_disjoints": pol["agent"]["ic_bas"] > pol["aleatoire"]["ic_haut"],
        "bat_le_hasard": pol["agent"]["moyenne"] > pol["aleatoire"]["moyenne"],
        "ic_disjoints_preferee": res["agent_touche_preferee"]["ic_bas"] > pol["aleatoire"]["ic_haut"],
    }
    res["duree_s"] = time.time() - debut
    (out / "eval.json").write_text(json.dumps({k: v for k, v in res.items() if k != "gif_images"}, indent=1))
    return res
