"""Acteur-critique : un encodeur d'images partagé, une mémoire LSTM et deux têtes (§6.6, architecture de DIAMOND).

L'agent ne voit que l'image courante, comme un joueur ; sa mémoire (LSTM) lui donne le passé récent,
par exemple la direction de la balle. L'acteur donne une probabilité pour chaque touche, le critique
estime les points que l'agent peut encore espérer. Les deux têtes partent de zéro : au départ,
toutes les touches sont équiprobables et la valeur estimée est nulle.
"""

from __future__ import annotations

import torch
from torch import nn

from dreamengine.world_model.unet import _groups

LSTMState = tuple[torch.Tensor, torch.Tensor]


class SmallResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.f = nn.Sequential(
            nn.GroupNorm(_groups(c_in), c_in),
            nn.SiLU(),
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(_groups(c_out), c_out),
            nn.SiLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
        )
        self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.f(x)


class ActorCritic(nn.Module):
    def __init__(self, num_actions: int, channels: list[int], lstm: int, img_size: int = 64) -> None:
        super().__init__()
        couches: list[nn.Module] = [nn.Conv2d(3, channels[0], 3, padding=1)]
        c_prev = channels[0]
        for c in channels:  # chaque niveau divise la taille de l'image par 2
            couches += [SmallResBlock(c_prev, c), nn.MaxPool2d(2)]
            c_prev = c
        self.encoder = nn.Sequential(*couches, nn.Flatten())
        cote = img_size // 2 ** len(channels)
        self.lstm = nn.LSTMCell(c_prev * cote * cote, lstm)
        self.actor = nn.Linear(lstm, num_actions)
        self.critic = nn.Linear(lstm, 1)
        for tete in (self.actor, self.critic):
            nn.init.zeros_(tete.weight)
            nn.init.zeros_(tete.bias)

    def initial_state(self, batch: int, device: torch.device) -> LSTMState:
        h = torch.zeros(batch, self.lstm.hidden_size, device=device)
        return h, h.clone()

    def forward(self, obs: torch.Tensor, state: LSTMState) -> tuple[torch.Tensor, torch.Tensor, LSTMState]:
        """obs (B, 3, H, W) dans [-1, 1] ; renvoie les logits de l'acteur (B, A), la valeur (B,) et le nouvel état."""
        h, c = self.lstm(self.encoder(obs), state)
        return self.actor(h), self.critic(h)[:, 0], (h, c)

    def burn_in(self, frames: torch.Tensor, state: LSTMState | None = None) -> LSTMState:
        """Met la mémoire en route sur une suite d'images (B, T, 3, H, W), sans rien décider."""
        if state is None:
            state = self.initial_state(len(frames), frames.device)
        for t in range(frames.shape[1]):
            *_, state = self(frames[:, t], state)
        return state


def build_actor_critic(cfg, num_actions: int) -> ActorCritic:
    return ActorCritic(num_actions, list(cfg.agent.channels), cfg.agent.lstm)


class Joueur:
    """L'agent en train de jouer des parties entières (vrai jeu ou rêve), avec l'une de deux mémoires (D-044).

    - `memoire = 0` : mémoire continue, le LSTM garde tout depuis le début de la partie.
    - `memoire = k` : mémoire glissante ; à chaque pas, la mémoire repart de zéro et relit les k dernières
      images. L'agent n'a appris qu'avec 4 à 18 images en mémoire (3 de mise en route, puis 15 pas) :
      une partie de plusieurs centaines de pas le sort de ce qu'il connaît, pas la mémoire glissante.

    Dans les deux cas, la partie commence comme à l'entraînement : la première image est répétée pour
    former le contexte (D-015) et sert à mettre la mémoire en route.
    """

    def __init__(self, agent: ActorCritic, memoire: int = 0) -> None:
        if memoire and memoire < 4:
            raise ValueError("la mémoire glissante doit compter au moins 4 images (contexte de départ)")
        self.agent, self.memoire = agent, memoire

    @torch.no_grad()
    def debut(self, images: torch.Tensor) -> None:
        """Met la mémoire en route avant la première décision, comme à l'entraînement.

        images (B, 3, H, W) : la première image de chaque partie, répétée pour former le contexte ;
        ou (B, 3, 3, H, W) : les 3 vraies images qui précèdent l'image courante (D-051). Dans [-1, 1].
        """
        contexte = images[:, None].expand(-1, 3, -1, -1, -1) if images.dim() == 4 else images
        if self.memoire:
            self.fenetre = contexte.clone()  # les images d'avant l'image courante
        else:
            self.state = self.agent.burn_in(contexte)

    @torch.no_grad()
    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        """obs (B, 3, H, W) : l'image courante ; renvoie les logits de l'acteur (B, A)."""
        if not self.memoire:
            logits, _, self.state = self.agent(obs, self.state)
            return logits
        sequence = torch.cat([self.fenetre, obs[:, None]], dim=1)[:, -self.memoire :]
        logits, *_ = self.agent(sequence[:, -1], self.agent.burn_in(sequence[:, :-1]))
        self.fenetre = sequence[:, -(self.memoire - 1) :]
        return logits
