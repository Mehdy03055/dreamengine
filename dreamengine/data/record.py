"""`dream record` : collecte parallèle d'épisodes, sur plusieurs processus.

Chaque processus joue sa part des transitions avec son propre générateur aléatoire et écrit ses
épisodes lui-même ; le processus principal suit la progression puis met à jour l'index. Une même
graine et un même nombre de processus redonnent exactement les mêmes épisodes.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import queue
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from dreamengine.config import Config
from dreamengine.data.collect import MixScheduler, run_episode
from dreamengine.data.storage import EpisodeIndex, episode_entry, save_episode
from dreamengine.games.registry import make


@dataclass
class _Task:
    game: str
    params: dict[str, Any]
    quota: int
    mix: dict[str, float]
    epsilon: float
    val_fraction: float
    seed_seq: np.random.SeedSequence
    session: int
    worker: int
    data_dir: Path
    progress: Any  # file partagée : longueur de chaque épisode terminé


def _worker(task: _Task) -> list[dict[str, Any]]:
    env = make(task.game, task.params)
    rng = np.random.default_rng(task.seed_seq)
    mix = MixScheduler(task.mix)
    entries = []
    while mix.total < task.quota:
        policy = mix.next_policy()
        seed = int(rng.integers(2**31 - 1))
        ep = run_episode(env, policy, seed, rng, task.epsilon)
        ep_id = f"{task.session:03d}-{task.worker:02d}-{len(entries):06d}"
        save_episode(task.data_dir / "episodes" / f"{ep_id}.npz", ep)
        entries.append(episode_entry(ep_id, ep, policy, seed, task.val_fraction))
        mix.add(policy, len(ep))
        task.progress.put(len(ep))
    return entries


def record(cfg: Config, runs_dir: Path, transitions: int, workers: int) -> dict[str, Any]:
    """Collecte au moins `transitions` transitions et les ajoute à l'index ; renvoie un résumé de la session."""
    game = cfg.game.name
    data_dir = Path(runs_dir) / game / "data"
    index = EpisodeIndex.load(data_dir, game)
    session = index.next_session()
    seeds = np.random.SeedSequence([cfg.collect.seed, session]).spawn(workers)
    quotas = [transitions // workers + (1 if w < transitions % workers else 0) for w in range(workers)]

    debut = time.perf_counter()
    ctx = mp.get_context("spawn")  # identique sous Linux, macOS et Windows
    with ctx.Manager() as manager, ctx.Pool(workers) as pool:
        file = manager.Queue()
        taches = [
            _Task(game, cfg.game.params, quotas[w], cfg.collect.mix.as_dict(), cfg.collect.epsilon,
                  cfg.data.val_fraction, seeds[w], session, w, data_dir, file)
            for w in range(workers)
        ]  # fmt: skip
        resultats = [pool.apply_async(_worker, (t,)) for t in taches]
        colonnes = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeRemainingColumn())
        with Progress(*colonnes) as progress:
            barre = progress.add_task(f"Collecte {game}", total=transitions)
            while not all(r.ready() for r in resultats):
                with contextlib.suppress(queue.Empty):
                    progress.advance(barre, file.get(timeout=0.2))
            while not file.empty():
                progress.advance(barre, file.get())
        entries = [e for r in resultats for e in r.get()]  # relance l'erreur d'un processus s'il y en a eu
    duree = time.perf_counter() - debut

    index.add(entries)
    index.save()
    n = sum(e["length"] for e in entries)
    return {
        "session": session,
        "episodes": len(entries),
        "transitions": n,
        "duree_s": duree,
        "debit": n / duree,
        "taille_octets": sum((data_dir / e["file"]).stat().st_size for e in entries),
        "index": index.summary(),
    }
