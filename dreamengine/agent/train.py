"""Apprentissage de l'agent dans le rêve : REINFORCE avec baseline de valeur et λ-returns (§6.6).

À chaque mise à jour, l'agent joue un lot de courtes parties imaginées. Le λ-return d'un pas mélange
les points obtenus ensuite dans la trajectoire et l'estimation du critique pour la suite. L'acteur
renforce les touches qui ont fait mieux que prévu par le critique (l'avantage) ; le critique apprend
à prévoir le λ-return ; le bonus d'entropie retient l'agent de se figer trop tôt sur une stratégie.
"""

from __future__ import annotations

import copy
import json
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dreamengine.agent.actor_critic import ActorCritic, build_actor_critic
from dreamengine.agent.imagination import Contextes, Trajectoires, imaginer, rejouer_valeurs
from dreamengine.config import AgentSection, Config
from dreamengine.world_model.train import CHECKPOINT, _save_atomic

GARDES = "checkpoints"  # sous-dossier des checkpoints gardés (un tous les `keep_every`)
MEILLEUR = "best.pt"  # meilleur agent selon les points imaginés (D-045)


def lambda_returns(
    recompenses: torch.Tensor, fins: torch.Tensor, valeurs: torch.Tensor, gamma: float, lam: float
) -> torch.Tensor:
    """λ-returns (B, H) : G_t = r_t + γ (1 - fin_t) [(1 - λ) V_{t+1} + λ G_{t+1}], avec G_H = V_H.

    recompenses et fins (B, H), valeurs (B, H + 1).
    """
    g = valeurs[:, -1]
    sortie = []
    for t in reversed(range(recompenses.shape[1])):
        suite = (1 - lam) * valeurs[:, t + 1] + lam * g
        g = recompenses[:, t] + gamma * (~fins[:, t]).float() * suite
        sortie.append(g)
    return torch.stack(sortie[::-1], dim=1)


def agent_loss(
    traj: Trajectoires, a: AgentSection, valeurs_cible: torch.Tensor | None = None
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pertes de l'acteur et du critique. `valeurs_cible` (B, H + 1) : valeurs du critique de référence,
    qui estiment la suite dans les λ-returns (D-045) ; à défaut, celles du critique lui-même."""
    valeurs = traj.valeurs.detach()
    suite = valeurs if valeurs_cible is None else valeurs_cible
    cible = lambda_returns(traj.recompenses, traj.fins, suite, a.gamma, a.td_lambda)
    m = traj.masque.float()
    n = m.sum().clamp(min=1)
    avantage = cible - valeurs[:, :-1]
    perte_acteur = -(traj.log_probs * avantage * m).sum() / n
    perte_entropie = -a.entropy * (traj.entropie * m).sum() / n
    perte_critique = ((traj.valeurs[:, :-1] - cible) ** 2 * m).sum() / n
    stats = {
        "perte_acteur": perte_acteur.item(),
        "perte_critique": perte_critique.item(),
        "entropie": ((traj.entropie * m).sum() / n).item(),
        "valeur": ((valeurs[:, :-1] * m).sum() / n).item(),
        "points_par_trajectoire": (traj.recompenses * m).sum(1).mean().item(),
        "fins_par_trajectoire": traj.fins.any(1).float().mean().item(),
    }
    return perte_acteur + perte_entropie + perte_critique, stats


@torch.no_grad()
def _suivre(reference: ActorCritic, agent: ActorCritic, garde: float) -> None:
    """Le critique de référence rattrape lentement l'agent : il garde `garde` de lui-même à chaque mise à jour."""
    for pr, p in zip(reference.parameters(), agent.parameters(), strict=True):
        pr.lerp_(p, 1 - garde)


def load_agent(path: Path, device: torch.device) -> tuple[ActorCritic, int]:
    """Recharge un agent (checkpoint principal ou gardé) ; renvoie l'agent et son nombre de mises à jour."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    agent = build_actor_critic(Config.model_validate(ckpt["config"]), ckpt["num_actions"]).to(device)
    agent.load_state_dict(ckpt["model"])
    return agent.eval(), ckpt["step"]


def train_agent(
    cfg: Config,
    num_actions: int,
    cache: Path,
    run_dir: Path,
    device: torch.device,
    steps: int | None = None,
    hours: float | None = None,
    restart: bool = False,
    log: Callable[[str], None] = print,
    dream=None,
) -> dict[str, Any]:
    """Entraîne (ou reprend) l'agent dans le rêve de `run_dir` ; renvoie un résumé. Ctrl-C sauvegarde."""
    a = cfg.agent
    target_steps = steps or a.steps
    out_dir = Path(run_dir) / "agent"
    (out_dir / GARDES).mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / CHECKPOINT

    if dream is None:
        from dreamengine.world_model.dream import DreamEnv

        dream = DreamEnv.from_run(Path(run_dir), device, compile=a.compile)
        if dream.reward_end is None:
            raise FileNotFoundError(f"pas de modèle récompense/fin dans {run_dir} : lancer d'abord dream train")
    reglage = {k: getattr(dream, k, None) for k in ("ctx_noise", "sampling_steps", "event_steps")}

    torch.manual_seed(a.seed)
    agent = build_actor_critic(cfg, num_actions).to(device)
    opt = torch.optim.AdamW(agent.parameters(), lr=a.lr, weight_decay=a.weight_decay, eps=1e-8)
    reference = copy.deepcopy(agent).requires_grad_(False).eval()  # critique de référence (D-045)
    points_recents: deque[float] = deque(maxlen=a.best_window)
    meilleur = {"step": None, "points": -float("inf")}
    step = 0
    if restart:  # les checkpoints d'un ancien apprentissage fausseraient la courbe et le meilleur agent
        for ancien in [*(out_dir / GARDES).glob("agent_*.pt"), out_dir / MEILLEUR]:
            ancien.unlink(missing_ok=True)
    if ckpt_path.exists() and not restart:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        agent.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        reference.load_state_dict(ckpt.get("reference", ckpt["model"]))
        points_recents.extend(ckpt.get("points_recents", []))
        meilleur = ckpt.get("meilleur", meilleur)
        step = ckpt["step"]
        log(f"Agent : reprise à la mise à jour {step:,}.")
    if step >= target_steps:
        log(f"Agent déjà entraîné ({step:,} mises à jour sur {target_steps:,}).")
        return {"step": step, "stopped": "deja_fait"}

    def etat(complet: bool) -> dict[str, Any]:
        e = {"step": step, "model": agent.state_dict(), "config": cfg.model_dump(), "num_actions": num_actions}
        if not complet:
            return e
        suivi = {"points_recents": list(points_recents), "meilleur": meilleur}
        return e | {"opt": opt.state_dict(), "reference": reference.state_dict()} | suivi

    contextes = Contextes(cache, a.seed)
    writer = SummaryWriter(out_dir / "tensorboard")
    log(f"Agent : {sum(p.numel() for p in agent.parameters()) / 1e6:.2f} M paramètres, sur {device}.")
    log(
        f"Rêve : {reglage['sampling_steps'] or cfg.diffusion.sampling_steps} passes, "
        f"{reglage['event_steps'] or 'pas de passes en plus'} après un événement, "
        f"bruit de contexte {reglage['ctx_noise']}. Objectif : {target_steps:,} mises à jour "
        f"de {a.batch_size} trajectoires de {a.horizon} pas."
    )

    debut, debut_step = time.time(), step
    fin_prevue = debut + hours * 3600 if hours is not None else None
    cumul: dict[str, list[float]] = {}
    arret = "objectif"
    agent.train()
    try:
        while step < target_steps:
            if fin_prevue is not None and time.time() >= fin_prevue:
                arret = "duree"
                break
            torch.manual_seed(a.seed * 1_000_003 + step)  # actions et bruit du rêve : reproductibles à la reprise
            frames, actions, _ = contextes.tirer(a.batch_size, step)
            traj = imaginer(agent, dream, frames, actions, a.horizon)
            valeurs_cible = rejouer_valeurs(reference, traj) if a.critic_ema > 0 else None
            perte, stats = agent_loss(traj, a, valeurs_cible)
            opt.zero_grad(set_to_none=True)
            perte.backward()
            stats["norme_gradient"] = torch.nn.utils.clip_grad_norm_(agent.parameters(), a.max_grad_norm).item()
            opt.step()
            _suivre(reference, agent, a.critic_ema)
            step += 1
            for k, v in stats.items():
                cumul.setdefault(k, []).append(v)
            points_recents.append(stats["points_par_trajectoire"])
            moyenne_recente = float(np.mean(points_recents))
            if len(points_recents) == a.best_window and moyenne_recente > meilleur["points"]:
                meilleur = {"step": step, "points": moyenne_recente}
                _save_atomic(etat(complet=False), out_dir / MEILLEUR)

            if step % a.log_every == 0 or step == target_steps:
                vitesse = (step - debut_step) / (time.time() - debut)
                moyennes = {k: float(np.mean(v)) for k, v in cumul.items()}
                for k, v in moyennes.items():
                    writer.add_scalar(f"agent/{k}", v, step)
                writer.add_scalar("agent/maj_par_s", vitesse, step)
                reste = (target_steps - step) / max(vitesse, 1e-9) / 3600
                log(
                    f"agent : {step:,}/{target_steps:,}  points imaginés {moyennes['points_par_trajectoire']:+.3f}  "
                    f"fins {moyennes['fins_par_trajectoire']:.0%}  entropie {moyennes['entropie']:.3f}  "
                    f"valeur {moyennes['valeur']:.2f}  {vitesse:.2f} maj/s  reste ~{reste:.1f} h"
                )
                cumul = {}
            if step % a.ckpt_every == 0:
                _save_atomic(etat(complet=True), ckpt_path)
            if step % a.keep_every == 0:
                _save_atomic(etat(complet=False), out_dir / GARDES / f"agent_{step:07d}.pt")
    except KeyboardInterrupt:
        arret = "interruption"
        log("Interruption : sauvegarde du checkpoint.")
    _save_atomic(etat(complet=True), ckpt_path)
    writer.close()
    if meilleur["step"] is not None:
        log(
            f"Meilleur agent selon le rêve : mise à jour {meilleur['step']:,} "
            f"({meilleur['points']:+.3f} point imaginé par trajectoire)."
        )
    resume = {"step": step, "arret": arret, "reve": reglage, "meilleur": meilleur if meilleur["step"] else None}
    (out_dir / "agent.json").write_text(json.dumps(resume, indent=1))
    return {"step": step, "stopped": arret}
