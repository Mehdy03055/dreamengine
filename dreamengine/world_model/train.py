"""Entraînement du world model de diffusion, avec reprise exacte après interruption.

Chaque pas d'entraînement tire son lot et son bruit à partir de (graine, numéro du pas) : un
entraînement interrompu puis repris suit exactement le même chemin qu'un entraînement d'une traite
(au déterminisme près des noyaux GPU).
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter

from dreamengine.config import Config
from dreamengine.data.dataset import TransitionDataset
from dreamengine.device import autocast
from dreamengine.world_model.diffusion import Denoiser, sample, to_uint8, to_unit
from dreamengine.world_model.unet import DenoiserNet

CHECKPOINT = "checkpoint.pt"


class StepBatchSampler(Sampler[list[int]]):
    """Lots tirés de (graine, numéro du pas) : reprendre au pas k redonne exactement les lots suivants."""

    def __init__(
        self, n: int, batch_size: int, seed: int, start_step: int = 0, probs: np.ndarray | None = None
    ) -> None:
        self.n, self.batch_size, self.seed, self.start_step = n, batch_size, seed, start_step
        self.cdf = None if probs is None else np.cumsum(probs)

    def __iter__(self) -> Iterator[list[int]]:
        for step in itertools.count(self.start_step):
            rng = np.random.default_rng([self.seed, step])
            if self.cdf is None:
                yield rng.integers(self.n, size=self.batch_size).tolist()
            else:  # tirage pondéré (sur-échantillonnage des événements rares)
                u = rng.random(self.batch_size) * self.cdf[-1]
                yield np.minimum(np.searchsorted(self.cdf, u, side="right"), self.n - 1).tolist()


def build_denoiser(cfg: Config, num_actions: int) -> Denoiser:
    wm = cfg.world_model
    net = DenoiserNet(num_actions=num_actions, channels=list(wm.channels), depths=list(wm.depths), cond=wm.cond)
    return Denoiser(net, cfg.diffusion)


def load_denoiser(path: Path, device: torch.device, ema: bool = True) -> Denoiser:
    """Recharge le dénoiseur d'un checkpoint (poids EMA par défaut, D-028)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = Config.model_validate(ckpt["config"])
    denoiser = build_denoiser(cfg, ckpt["num_actions"]).to(device)
    denoiser.load_state_dict(ckpt["ema" if ema else "model"])
    return denoiser.eval()


def _batch_to(batch: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, ...]:
    ctx = to_unit(batch["obs"].to(device, non_blocking=True))
    target = to_unit(batch["next_obs"].to(device, non_blocking=True))
    return ctx, batch["actions"].to(device, non_blocking=True), target


def _save_atomic(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def _update_ema(ema: Denoiser, model: Denoiser, decay: float) -> None:
    for pe, p in zip(ema.parameters(), model.parameters(), strict=True):
        pe.lerp_(p, 1 - decay)
    for be, b in zip(ema.buffers(), model.buffers(), strict=True):
        be.copy_(b)


@torch.no_grad()
def validation_loss(denoiser: Denoiser, val: TransitionDataset, cfg: Config, device: torch.device) -> float:
    """Perte moyenne sur des lots de validation fixes, avec un bruit fixe : comparable d'une mesure à l'autre."""
    wm = cfg.world_model
    rng = np.random.default_rng(12345)
    torch.manual_seed(12345)
    total = 0.0
    for _ in range(wm.val_batches):
        idx = rng.integers(len(val), size=wm.batch_size)
        batch = torch.utils.data.default_collate([val[int(i)] for i in idx])
        with autocast(device):
            total += denoiser.loss(*_batch_to(batch, device)).item()
    return total / wm.val_batches


@torch.no_grad()
def replay_rollout(denoiser: Denoiser, frames: np.ndarray, actions: np.ndarray, horizon: int, device) -> np.ndarray:
    """Rêve qui rejoue les actions d'un vrai épisode depuis ses 4 premières images ; (horizon, 64, 64, 3)."""
    ctx = to_unit(torch.from_numpy(frames[:4]).permute(0, 3, 1, 2)[None].to(device))
    sortie = []
    for t in range(horizon):
        acts = torch.from_numpy(actions[t : t + 4].astype(np.int64))[None].to(device)
        nxt = sample(denoiser, ctx, acts)
        sortie.append(to_uint8(nxt)[0].permute(1, 2, 0).cpu().numpy())
        ctx = torch.cat([ctx[:, 1:], nxt[:, None]], dim=1)
    return np.stack(sortie)


def _episode_apercu(val: TransitionDataset, horizon: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Plus long épisode de validation, tronqué à 4 + horizon images (rollout fixe d'un point de contrôle à l'autre)."""
    longueurs = np.bincount(val.sample_episode)
    if len(longueurs) == 0:
        return None
    e = int(np.argmax(longueurs))
    n = min(int(longueurs[e]), horizon + 3)
    f0, t0 = val.frame_start[e], val.trans_start[e]
    return np.array(val.frames[f0 : f0 + n + 1]), val.actions[t0 : t0 + n]


def train_world_model(
    cfg: Config,
    num_actions: int,
    cache: Path,
    out_dir: Path,
    device: torch.device,
    steps: int | None = None,
    hours: float | None = None,
    restart: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Entraîne (ou reprend) le world model ; renvoie un résumé. Ctrl-C sauvegarde avant de s'arrêter."""
    wm = cfg.world_model
    target_steps = steps or wm.steps
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / CHECKPOINT

    torch.manual_seed(wm.seed)
    denoiser = build_denoiser(cfg, num_actions).to(device)
    ema = copy.deepcopy(denoiser).requires_grad_(False)
    opt = torch.optim.AdamW(denoiser.parameters(), lr=wm.lr, weight_decay=wm.weight_decay, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, wm.warmup_steps)))
    step = 0
    if ckpt_path.exists() and not restart:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        denoiser.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        step = ckpt["step"]
        log(f"Reprise au pas {step:,}.")
    if step >= target_steps:
        log(f"World model déjà entraîné ({step:,} pas sur {target_steps:,}).")
        return {"step": step, "stopped": "deja_fait"}

    def sauvegarder() -> None:
        etat = {
            "step": step,
            "model": denoiser.state_dict(),
            "ema": ema.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "config": cfg.model_dump(),
            "num_actions": num_actions,
        }
        _save_atomic(etat, ckpt_path)

    train, val = TransitionDataset(cache, "train"), TransitionDataset(cache, "val")
    loader = DataLoader(
        train,
        batch_sampler=StepBatchSampler(len(train), wm.batch_size, wm.seed, start_step=step),
        num_workers=wm.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=wm.num_workers > 0,
    )
    model = torch.compile(denoiser) if wm.compile and device.type == "cuda" else denoiser
    apercu = _episode_apercu(val, wm.rollout_steps)
    writer = SummaryWriter(out_dir / "tensorboard")
    log(f"World model : {sum(p.numel() for p in denoiser.parameters()) / 1e6:.2f} M paramètres, sur {device}.")
    log(f"Entraînement : {len(train):,} transitions, validation : {len(val):,}, objectif {target_steps:,} pas.")

    debut, debut_step, fin_prevue = time.time(), step, (time.time() + hours * 3600 if hours is not None else None)
    pertes, arret = [], "objectif"
    denoiser.train()
    try:
        for batch in loader:
            if step >= target_steps:
                break
            if fin_prevue is not None and time.time() >= fin_prevue:
                arret = "duree"
                break
            torch.manual_seed(wm.seed * 1_000_003 + step)  # bruit du pas : reproductible à la reprise
            with autocast(device):
                perte = model(*_batch_to(batch, device))
            opt.zero_grad(set_to_none=True)
            perte.backward()
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), wm.max_grad_norm)
            opt.step()
            sched.step()
            _update_ema(ema, denoiser, min(wm.ema_decay, (1 + step) / (10 + step)))
            step += 1
            pertes.append(perte.item())

            if step % 100 == 0 or step == target_steps:
                vitesse = (step - debut_step) / (time.time() - debut)
                writer.add_scalar("world_model/perte_train", float(np.mean(pertes)), step)
                writer.add_scalar("world_model/pas_par_s", vitesse, step)
                reste = (target_steps - step) / max(vitesse, 1e-9) / 3600
                log(
                    f"pas {step:,}/{target_steps:,}  perte {np.mean(pertes):.4f}  "
                    f"{vitesse:.1f} pas/s  reste ~{reste:.1f} h"
                )
                pertes = []
            if step % wm.ckpt_every == 0:
                sauvegarder()
            if step % wm.eval_every == 0 or step == target_steps:
                pv = validation_loss(ema, val, cfg, device)
                writer.add_scalar("world_model/perte_val", pv, step)
                log(f"pas {step:,}  perte de validation (EMA) {pv:.4f}")
                if apercu is not None:
                    _enregistrer_apercu(ema, apercu, wm.rollout_steps, out_dir, writer, step, device)
                torch.manual_seed(wm.seed * 1_000_003 + step)
    except KeyboardInterrupt:
        arret = "interruption"
        log("Interruption : sauvegarde du checkpoint.")
    sauvegarder()
    writer.close()
    (out_dir / "world_model.json").write_text(json.dumps({"step": step, "arret": arret}, indent=1))
    return {"step": step, "stopped": arret}


def _enregistrer_apercu(ema, apercu, horizon, out_dir: Path, writer, step: int, device) -> None:
    from dreamengine.human import save_gif

    frames, actions = apercu
    h = min(horizon, len(actions) - 3)
    reve = replay_rollout(ema, frames, actions, h, device)
    vrai = frames[4 : 4 + h]
    cote_a_cote = np.concatenate([vrai, np.full((h, 64, 2, 3), 128, np.uint8), reve], axis=2)
    save_gif(list(cote_a_cote), out_dir / "rollouts" / f"pas_{step:07d}.gif", fps=8)
    planche = np.concatenate(list(cote_a_cote[:: max(1, h // 8)]), axis=0)  # vrai | rêve, une ligne par instant
    writer.add_image("world_model/vrai_vs_reve", planche, step, dataformats="HWC")
