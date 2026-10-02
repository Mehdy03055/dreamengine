"""Diffusion au formalisme EDM (Karras et al., 2022) : préconditionnement, perte et échantillonneur d'Euler.

Les images sont manipulées dans [-1, 1]. Le dénoiseur D(x; σ) = c_skip·x + c_out·F(c_in·x, c_noise)
estime l'image propre à partir d'une image bruitée au niveau σ ; F est le U-Net de `unet.py`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from dreamengine.config import DiffusionSection
from dreamengine.world_model.unet import DenoiserNet


def to_unit(frames: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> float [-1, 1]."""
    return frames.float() / 127.5 - 1


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """float [-1, 1] -> uint8 [0, 255]."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def _bcast(v: torch.Tensor) -> torch.Tensor:
    return v[:, None, None, None]


class Denoiser(nn.Module):
    def __init__(self, net: DenoiserNet, cfg: DiffusionSection) -> None:
        super().__init__()
        self.net = net
        self.cfg = cfg

    def conditioners(self, sigma: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """(c_in, c_out, c_skip, c_noise) ; σ inclut l'offset noise, comme dans DIAMOND."""
        sd = self.cfg.sigma_data
        s = (sigma**2 + self.cfg.sigma_offset_noise**2).sqrt()
        c_in = 1 / (s**2 + sd**2).sqrt()
        c_skip = sd**2 / (s**2 + sd**2)
        c_out = s * sd / (s**2 + sd**2).sqrt()
        return c_in, c_out, c_skip, s.log() / 4

    @staticmethod
    def ctx_noise_code(sigma_ctx: torch.Tensor) -> torch.Tensor:
        return (sigma_ctx + 1e-3).log() / 4

    def _raw(self, noisy, sigma, context, actions, sigma_ctx) -> tuple[torch.Tensor, ...]:
        c_in, c_out, c_skip, c_noise = self.conditioners(sigma)
        out = self.net(
            noisy * _bcast(c_in),
            c_noise,
            context.flatten(1, 2) / self.cfg.sigma_data,
            actions,
            self.ctx_noise_code(sigma_ctx),
        )
        return out, c_out, c_skip

    def denoise(self, noisy, sigma, context, actions, sigma_ctx, quantize: bool = True) -> torch.Tensor:
        """Estimation de l'image propre ; arrondie aux 256 niveaux d'un pixel par défaut (D-029)."""
        out, c_out, c_skip = self._raw(noisy, sigma, context, actions, sigma_ctx)
        d = _bcast(c_skip) * noisy + _bcast(c_out) * out.float()
        return to_unit(to_uint8(d)) if quantize else d

    def forward(self, context: torch.Tensor, actions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """La perte d'entraînement : c'est elle que `torch.compile` compile."""
        return self.loss(context, actions, target)

    def loss(self, context: torch.Tensor, actions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """context (B, 4, 3, H, W) et target (B, 3, H, W) dans [-1, 1] ; actions (B, 4)."""
        b, dev, cfg = target.shape[0], target.device, self.cfg
        sigma = (torch.randn(b, device=dev) * cfg.train_sigma_scale + cfg.train_sigma_loc).exp()
        sigma = sigma.clamp(cfg.train_sigma_min, cfg.train_sigma_max)
        # Bruit de contexte d'un niveau aléatoire, donné au réseau : parade contre la dérive (§6.3, D-027).
        sigma_ctx = torch.rand(b, device=dev) * cfg.ctx_noise_max
        context = context + torch.randn_like(context) * sigma_ctx[:, None, None, None, None]
        offset = cfg.sigma_offset_noise * torch.randn(b, target.shape[1], 1, 1, device=dev)
        noisy = target + offset + torch.randn_like(target) * _bcast(sigma)
        out, c_out, c_skip = self._raw(noisy, sigma, context, actions, sigma_ctx)
        cible = (target - _bcast(c_skip) * noisy) / _bcast(c_out)
        return F.mse_loss(out.float(), cible)


def build_sigmas(steps: int, sigma_min: float, sigma_max: float, rho: float) -> torch.Tensor:
    """Calendrier de Karras : `steps` niveaux de σ_max à σ_min, puis 0."""
    t = torch.linspace(0, 1, steps)
    sigmas = (sigma_max ** (1 / rho) + t * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([sigmas, torch.zeros(1)])


@torch.no_grad()
def sample(
    denoiser: Denoiser,
    context: torch.Tensor,
    actions: torch.Tensor,
    ctx_noise: float = 0.0,
    steps: int | None = None,
    churn: float | None = None,
) -> torch.Tensor:
    """Génère l'image suivante (B, 3, H, W) dans [-1, 1] par la méthode d'Euler.

    `ctx_noise` : niveau de bruit ajouté au contexte et annoncé au réseau (choisi sur la dérive, D-027).
    `churn` : γ de l'échantillonneur stochastique d'EDM (Karras et al., algorithme 2). À chaque passe, le
    niveau de bruit est remonté de σ à σ·(1 + γ) en rajoutant du bruit frais avant de débruiter ; ce peu de
    hasard aide le réseau à trancher entre plusieurs issues possibles (D-033). 0 : Euler déterministe.
    """
    cfg = denoiser.cfg
    b, dev = context.shape[0], context.device
    gamma = min(cfg.churn if churn is None else churn, 2**0.5 - 1)
    sigmas = build_sigmas(steps or cfg.sampling_steps, cfg.sigma_min, cfg.sigma_max, cfg.rho).to(dev)
    sigma_ctx = torch.full((b,), float(ctx_noise), device=dev)
    if ctx_noise > 0:
        context = context + torch.randn_like(context) * ctx_noise
    x = torch.randn(b, *context.shape[2:], device=dev) * sigmas[0]
    for s, s_next in zip(sigmas[:-1], sigmas[1:], strict=True):
        if gamma > 0:
            s_hat = s * (1 + gamma)
            x = x + torch.randn_like(x) * (s_hat**2 - s**2).sqrt()
            s = s_hat
        denoised = denoiser.denoise(x, s.expand(b), context, actions, sigma_ctx)
        x = x + (x - denoised) / s * (s_next - s)
    return x
