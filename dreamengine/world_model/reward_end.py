"""Modèle récompense/fin de partie : CNN + LSTM (cahier des charges, §6.3 ; architecture de DIAMOND, D-029).

À chaque pas, il voit l'image courante, l'action jouée et l'image suivante, et prédit la récompense
(classes -1, 0, +1) et la fin de partie (non, oui). Le LSTM garde la mémoire des pas précédents.
Il est entraîné sur des séquences où les événements rares (pomme, mort, brique) sont sur-représentés.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, default_collate
from torch.utils.tensorboard import SummaryWriter

from dreamengine.config import Config
from dreamengine.data.dataset import SegmentDataset
from dreamengine.device import autocast
from dreamengine.world_model.diffusion import to_unit
from dreamengine.world_model.train import CHECKPOINT, StepBatchSampler, _save_atomic
from dreamengine.world_model.unet import ResBlock

LSTMState = tuple[torch.Tensor, torch.Tensor]


class RewardEndModel(nn.Module):
    def __init__(
        self,
        num_actions: int,
        channels: list[int],
        depths: list[int],
        cond: int,
        lstm: int,
        img_size: int = 64,
    ) -> None:
        super().__init__()
        self.action_emb = nn.Embedding(num_actions, cond)
        self.conv_in = nn.Conv2d(6, channels[0], 3, padding=1)  # image courante + image suivante
        self.blocks, self.downsample = nn.ModuleList(), nn.ModuleList()
        c_prev = channels[0]
        for i, (c, d) in enumerate(zip(channels, depths, strict=True)):
            self.blocks.append(nn.ModuleList([ResBlock(c_prev if j == 0 else c, c, cond) for j in range(d)]))
            dernier = i == len(channels) - 1
            self.downsample.append(nn.Identity() if dernier else nn.Conv2d(c, c, 3, stride=2, padding=1))
            c_prev = c
        cote = img_size // 2 ** (len(channels) - 1)
        self.lstm = nn.LSTM(c_prev * cote * cote, lstm, batch_first=True)
        self.head = nn.Sequential(nn.Linear(lstm, lstm), nn.SiLU(), nn.Linear(lstm, 3 + 2))

    def forward(
        self,
        obs: torch.Tensor,  # (B, T, 3, H, W) dans [-1, 1]
        actions: torch.Tensor,  # (B, T)
        next_obs: torch.Tensor,  # (B, T, 3, H, W)
        state: LSTMState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, LSTMState]:
        """Renvoie les logits de récompense (B, T, 3), de fin (B, T, 2) et l'état du LSTM."""
        b, t = actions.shape
        x = self.conv_in(torch.cat([obs, next_obs], dim=2).flatten(0, 1))
        c = self.action_emb(actions.flatten())
        for blocks, ds in zip(self.blocks, self.downsample, strict=True):
            for blk in blocks:
                x = blk(x, c)
            x = ds(x)
        x, state = self.lstm(x.reshape(b, t, -1).float(), state)
        logits = self.head(x)
        return logits[..., :3], logits[..., 3:], state


def build_reward_end(cfg: Config, num_actions: int) -> RewardEndModel:
    r = cfg.reward_end
    return RewardEndModel(num_actions, list(r.channels), list(r.depths), r.cond, r.lstm)


def load_reward_end(path: Path, device: torch.device) -> RewardEndModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_reward_end(Config.model_validate(ckpt["config"]), ckpt["num_actions"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()


def _sur_le_device(batch: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, ...]:
    frames = to_unit(batch["frames"].to(device, non_blocking=True))
    return (
        frames[:, :-1],
        batch["actions"].to(device),
        frames[:, 1:],
        batch["rewards"].to(device) + 1,  # classes 0, 1, 2 pour -1, 0, +1
        batch["terminated"].to(device).long(),
        batch["mask"].to(device),
    )


def reward_end_loss(model: RewardEndModel, batch, device) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    obs, actions, next_obs, cible_r, cible_f, mask = _sur_le_device(batch, device)
    logits_r, logits_f, _ = model(obs, actions, next_obs)
    perte_r = F.cross_entropy(logits_r[mask].float(), cible_r[mask])
    perte_f = F.cross_entropy(logits_f[mask].float(), cible_f[mask])
    return perte_r + perte_f, {"perte_recompense": perte_r.detach(), "perte_fin": perte_f.detach()}


def f1(pred: np.ndarray, cible: np.ndarray, classe: int) -> float | None:
    """F1 de la classe `classe` ; None si elle n'apparaît ni dans les prédictions ni dans les cibles."""
    vp = int(((pred == classe) & (cible == classe)).sum())
    fp = int(((pred == classe) & (cible != classe)).sum())
    fn = int(((pred != classe) & (cible == classe)).sum())
    if vp + fp + fn == 0:
        return None
    return 2 * vp / (2 * vp + fp + fn)


@torch.no_grad()
def evaluate_reward_end(model: RewardEndModel, val: SegmentDataset, n_segments: int, device) -> dict[str, Any]:
    """F1 sur les événements rares (§6.4), sur des séquences de validation qui se suivent sans se chevaucher."""
    model.eval()
    b = val.base
    departs = [i for i in range(len(val)) if b.sample_t[i] % val.seq_len == 0][:n_segments]
    preds_r, cibles_r, preds_f, cibles_f = [], [], [], []
    for k in range(0, len(departs), 64):
        batch = default_collate([val[i] for i in departs[k : k + 64]])
        obs, actions, next_obs, cible_r, cible_f, mask = _sur_le_device(batch, device)
        with autocast(device):
            logits_r, logits_f, _ = model(obs, actions, next_obs)
        preds_r.append(logits_r.argmax(-1)[mask].cpu())
        cibles_r.append(cible_r[mask].cpu())
        preds_f.append(logits_f.argmax(-1)[mask].cpu())
        cibles_f.append(cible_f[mask].cpu())
    model.train()
    pr, cr = torch.cat(preds_r).numpy(), torch.cat(cibles_r).numpy()
    pf, cf = torch.cat(preds_f).numpy(), torch.cat(cibles_f).numpy()
    return {
        "f1_recompense_pos": f1(pr, cr, 2),
        "f1_recompense_neg": f1(pr, cr, 0),
        "f1_fin": f1(pf, cf, 1),
        "transitions": int(len(cr)),
        "evenements": {"pos": int((cr == 2).sum()), "neg": int((cr == 0).sum()), "fin": int((cf == 1).sum())},
    }


def probabilites_de_tirage(has_event: np.ndarray, rare_fraction: float) -> np.ndarray | None:
    """Probabilités de tirage telles qu'une part `rare_fraction` des séquences contienne un événement rare."""
    n_rare = int(has_event.sum())
    if n_rare == 0 or n_rare == len(has_event) or rare_fraction == 0:
        return None
    poids = np.where(has_event, rare_fraction / n_rare, (1 - rare_fraction) / (len(has_event) - n_rare))
    return poids / poids.sum()


def train_reward_end(
    cfg: Config,
    num_actions: int,
    cache: Path,
    out_dir: Path,
    device: torch.device,
    steps: int | None = None,
    restart: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    r = cfg.reward_end
    target_steps = steps or r.steps
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / CHECKPOINT

    torch.manual_seed(r.seed)
    model = build_reward_end(cfg, num_actions).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=r.lr, weight_decay=r.weight_decay, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, r.warmup_steps)))
    step = 0
    if ckpt_path.exists() and not restart:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "opt" not in ckpt:
            raise ValueError(f"{ckpt_path} vient de poids téléchargés : impossible de reprendre, ajouter --restart")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        step = ckpt["step"]
        log(f"Modèle récompense/fin : reprise au pas {step:,}.")
    if step >= target_steps:
        log(f"Modèle récompense/fin déjà entraîné ({step:,} pas).")
        return {"step": step, "stopped": "deja_fait"}

    def sauvegarder() -> None:
        etat = {"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}
        _save_atomic(etat | {"config": cfg.model_dump(), "num_actions": num_actions}, ckpt_path)

    train, val = SegmentDataset(cache, "train", r.seq_len), SegmentDataset(cache, "val", r.seq_len)
    probs = probabilites_de_tirage(train.has_event, r.rare_fraction)
    loader = DataLoader(
        train,
        batch_sampler=StepBatchSampler(len(train), r.batch_size, r.seed, start_step=step, probs=probs),
        num_workers=r.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=r.num_workers > 0,
    )
    writer = SummaryWriter(out_dir / "tensorboard")
    log(f"Modèle récompense/fin : {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M paramètres.")
    log(f"Séquences avec un événement rare : {train.has_event.mean():.1%} des données, {r.rare_fraction:.0%} des lots.")

    debut, debut_step, pertes, arret = time.time(), step, [], "objectif"
    model.train()
    try:
        for batch in loader:
            if step >= target_steps:
                break
            with autocast(device):
                perte, _ = reward_end_loss(model, batch, device)
            opt.zero_grad(set_to_none=True)
            perte.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), r.max_grad_norm)
            opt.step()
            sched.step()
            step += 1
            pertes.append(perte.item())
            if step % 100 == 0 or step == target_steps:
                vitesse = (step - debut_step) / (time.time() - debut)
                writer.add_scalar("reward_end/perte_train", float(np.mean(pertes)), step)
                log(f"récompense/fin : pas {step:,}/{target_steps:,}  perte {np.mean(pertes):.4f}  {vitesse:.1f} pas/s")
                pertes = []
            if step % r.ckpt_every == 0:
                sauvegarder()
            if step % r.eval_every == 0 or step == target_steps:
                m = evaluate_reward_end(model, val, r.val_segments, device)
                for cle in ("f1_recompense_pos", "f1_recompense_neg", "f1_fin"):
                    if m[cle] is not None:
                        writer.add_scalar(f"reward_end/{cle}", m[cle], step)
                log(f"récompense/fin : pas {step:,}  F1 validation {_format_f1(m)}")
    except KeyboardInterrupt:
        arret = "interruption"
        log("Interruption : sauvegarde du checkpoint.")
    sauvegarder()
    writer.close()
    metriques = evaluate_reward_end(model, val, r.val_segments, device)
    (out_dir / "reward_end.json").write_text(json.dumps({"step": step, "arret": arret} | metriques, indent=1))
    return {"step": step, "stopped": arret, "metriques": metriques}


def _format_f1(m: dict[str, Any]) -> str:
    noms = {"f1_recompense_pos": "+1", "f1_recompense_neg": "-1", "f1_fin": "fin"}
    return ", ".join(f"{n} {m[c]:.2f}" if m[c] is not None else f"{n} n/a" for c, n in noms.items())
