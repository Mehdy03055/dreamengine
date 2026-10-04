"""Le rêve : un environnement simulé entièrement par le world model.

`DreamEnv` a la même logique que le vrai jeu : `reset` part de 4 vraies images (et des 3 actions
qui les séparent), puis chaque `step(action)` génère l'image suivante et prédit la récompense et la
fin de partie. Il fonctionne par lots (B rêves en parallèle sur le GPU) ; il sert à la mesure de la
dérive, à `dream play` et à l'agent de la semaine 3.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from dreamengine.device import autocast
from dreamengine.world_model.diffusion import Denoiser, sample, to_uint8, to_unit
from dreamengine.world_model.reward_end import LSTMState, RewardEndModel


def _tenseur(x, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Tableau numpy, liste ou tenseur (déjà sur le GPU, par exemple les touches de l'agent) vers `device`.

    Passer par numpy échouerait pour un tenseur du GPU : il doit être déplacé tel quel.
    """
    if not torch.is_tensor(x):
        x = np.asarray(x)
    return torch.as_tensor(x, device=device, dtype=dtype)


class DreamEnv:
    def __init__(
        self,
        denoiser: Denoiser,
        reward_end: RewardEndModel | None,
        device: torch.device,
        ctx_noise: float = 0.0,
        sampling_steps: int | None = None,
        churn: float | None = None,
        compile: bool = False,
        event_steps: int | None = None,
    ) -> None:
        self.denoiser, self.reward_end, self.device = denoiser.eval(), reward_end, device
        self.ctx_noise, self.sampling_steps, self.churn = ctx_noise, sampling_steps, churn
        # Passes adaptatives (D-034) : une image où le modèle récompense/fin voit un point marqué est
        # regénérée avec `event_steps` passes, car c'est là que le jeu tire du hasard (nouvelle pomme).
        self.event_steps = event_steps
        if compile and device.type == "cuda":  # en jeu, batch 1 : la compilation double la vitesse (D-003)
            self.denoiser.net = torch.compile(self.denoiser.net)
        if reward_end is not None:
            reward_end.eval()
        self.ctx: torch.Tensor | None = None  # (B, 4, 3, H, W) dans [-1, 1]
        self.prev_actions: torch.Tensor | None = None  # (B, 3) : actions entre les images du contexte
        self.state: LSTMState | None = None

    @classmethod
    def from_run(cls, run_dir: Path, device: torch.device, **kw) -> DreamEnv:
        """Charge le world model (poids EMA) et, s'il existe, le modèle récompense/fin de `runs/<jeu>/`."""
        from dreamengine.world_model.reward_end import load_reward_end
        from dreamengine.world_model.train import CHECKPOINT, load_denoiser

        denoiser = load_denoiser(Path(run_dir) / "world_model" / CHECKPOINT, device)
        chemin_re = Path(run_dir) / "reward_end" / CHECKPOINT
        reward_end = load_reward_end(chemin_re, device) if chemin_re.exists() else None
        reglage = Path(run_dir) / "world_model" / "dream.json"  # réglages choisis sur la dérive (D-027, D-033)
        if reglage.exists():
            for cle, valeur in json.loads(reglage.read_text()).items():
                kw.setdefault(cle, valeur)
        return cls(denoiser, reward_end, device, **kw)

    @torch.no_grad()
    def reset(self, frames, actions) -> torch.Tensor:
        """frames (B, 4, H, W, 3) uint8, actions (B, 3) ; renvoie la dernière image du contexte (B, H, W, 3)."""
        frames = _tenseur(frames, self.device)
        self.ctx = to_unit(frames.permute(0, 1, 4, 2, 3))
        self.prev_actions = _tenseur(actions, self.device, torch.long)
        self.state = None
        if self.reward_end is not None:  # mise en route de la mémoire sur les 3 transitions du contexte
            with autocast(self.device):
                *_, self.state = self.reward_end(self.ctx[:, :-1], self.prev_actions, self.ctx[:, 1:])
        return frames[:, -1]

    @torch.no_grad()
    def step(self, actions, actifs=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """actions (B,) ; renvoie l'image suivante (B, H, W, 3) uint8, la récompense (B,) et la fin (B,) prédites.

        `actifs` (B,) booléen, facultatif : les parties déjà finies (faux) ne sont plus générées (leur image
        reste figée, récompense 0, pas de fin), et une image où la fin de partie est prédite n'est pas
        regénérée après un événement, puisque la partie s'arrête là (D-042). Sans `actifs`, tout est généré.
        """
        if self.ctx is None:
            raise RuntimeError("appeler reset() avant step()")
        a = _tenseur(actions, self.device, torch.long).reshape(-1)
        actions4 = torch.cat([self.prev_actions, a[:, None]], dim=1)
        partiel = actifs is not None
        actifs = _tenseur(actifs, self.device, torch.bool) if partiel else torch.ones_like(a, dtype=torch.bool)
        with autocast(self.device):
            if bool(actifs.all()):
                image = self._generer(self.ctx, actions4, self.sampling_steps)
            else:
                image = to_uint8(self.ctx[:, -1])  # parties finies : image figée
                if bool(actifs.any()):
                    image[actifs] = self._generer(self.ctx[actifs], actions4[actifs], self.sampling_steps)
            suivante = to_unit(image)  # le contexte est exactement l'image montrée, arrondie au pixel
            if self.reward_end is not None:
                etat_avant = self.state
                logits_r, logits_f, self.state = self.reward_end(
                    self.ctx[:, -1:], a[:, None], suivante[:, None], etat_avant
                )
                evenement = (logits_r[:, 0].argmax(-1) != 1) & actifs  # un point marqué ou perdu est prédit
                if partiel:
                    evenement &= logits_f[:, 0].argmax(-1) == 0  # la partie continue après cette image
                if self.event_steps and evenement.any():
                    image[evenement] = self._generer(self.ctx[evenement], actions4[evenement], self.event_steps)
                    suivante = to_unit(image)
                    logits_r, logits_f, self.state = self.reward_end(
                        self.ctx[:, -1:], a[:, None], suivante[:, None], etat_avant
                    )
                recompense, fin = logits_r[:, 0].argmax(-1) - 1, logits_f[:, 0].argmax(-1).bool()
                recompense, fin = recompense * actifs, fin & actifs
            else:
                recompense = torch.zeros(len(a), dtype=torch.long, device=self.device)
                fin = torch.zeros(len(a), dtype=torch.bool, device=self.device)
        self.ctx = torch.cat([self.ctx[:, 1:], suivante[:, None]], dim=1)
        self.prev_actions = actions4[:, 1:]
        return image.permute(0, 2, 3, 1), recompense, fin

    def _generer(self, ctx: torch.Tensor, actions4: torch.Tensor, steps: int | None) -> torch.Tensor:
        return to_uint8(sample(self.denoiser, ctx, actions4, self.ctx_noise, steps, self.churn))


@torch.no_grad()
def replay(env: DreamEnv, frames: np.ndarray, actions: np.ndarray, horizon: int) -> np.ndarray:
    """Rejoue dans le rêve les actions de vrais épisodes, à partir de leurs 4 premières images.

    frames (B, ≥4, H, W, 3) et actions (B, ≥3 + horizon) ; renvoie les images rêvées (B, horizon, H, W, 3),
    à comparer aux vraies images frames[:, 4 : 4 + horizon].
    """
    env.reset(frames[:, :4], actions[:, :3])
    sortie = [env.step(actions[:, 3 + t])[0].cpu().numpy() for t in range(horizon)]
    return np.stack(sortie, axis=1)
