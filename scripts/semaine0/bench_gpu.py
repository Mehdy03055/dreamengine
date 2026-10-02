# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.4", "numpy"]
# ///
"""Banc d'essai de la semaine 0 (étapes 0.2 et 0.5 de docs/PLAN.md).

Mesure, sur la machine courante, ce qui décide de la faisabilité des semaines 2 et 3 :
- le débit d'entraînement d'un U-Net de diffusion d'environ 4 M de paramètres
  (taille DIAMOND sur Atari) en 64x64, pour plusieurs tailles de batch, et la VRAM consommée ;
- la vitesse d'inférence en conditions de jeu (batch 1, 3 pas d'Euler par image).

Ce n'est pas le world model du projet : seulement un modèle de même forme et de même coût.

Lancement : uv run scripts/semaine0/bench_gpu.py [--compile] [--quick]
"""

from __future__ import annotations

import argparse
import platform
import time

import torch
from torch import nn

CONTEXTE = 4  # images et actions de contexte
N_ACTIONS = 5  # Snake : rien, haut, bas, gauche, droite
TAILLE = 64


class AdaGroupNorm(nn.Module):
    """GroupNorm dont l'échelle et le décalage dépendent du conditionnement (actions + bruit)."""

    def __init__(self, ch: int, cond: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(32, ch, affine=False)
        self.proj = nn.Linear(cond, 2 * ch)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(c)[:, :, None, None].chunk(2, dim=1)
        return self.norm(x) * (1 + scale) + shift


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, cond: int) -> None:
        super().__init__()
        self.norm1 = AdaGroupNorm(c_in, cond)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2 = AdaGroupNorm(c_out, cond)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x, c)))
        h = self.conv2(self.act(self.norm2(h, c)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, chans: tuple[int, ...] = (64, 64, 64, 64), depth: int = 2, cond: int = 256) -> None:
        super().__init__()
        self.action_emb = nn.Embedding(N_ACTIONS, cond // CONTEXTE)
        self.noise_emb = nn.Sequential(nn.Linear(1, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.cond_mlp = nn.Sequential(nn.Linear(2 * cond, cond), nn.SiLU(), nn.Linear(cond, cond))

        self.conv_in = nn.Conv2d(3 * (CONTEXTE + 1), chans[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        c_prev = chans[0]
        for i, c in enumerate(chans):
            self.down.append(nn.ModuleList([ResBlock(c_prev if j == 0 else c, c, cond) for j in range(depth)]))
            self.downsample.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(chans) - 1 else nn.Identity())
            c_prev = c
        self.mid = nn.ModuleList([ResBlock(c_prev, c_prev, cond) for _ in range(2)])
        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i, c in reversed(list(enumerate(chans))):
            self.upsample.append(nn.Upsample(scale_factor=2) if i < len(chans) - 1 else nn.Identity())
            self.up.append(nn.ModuleList([ResBlock(c_prev + c if j == 0 else c, c, cond) for j in range(depth + 1)]))
            c_prev = c
        self.norm_out = nn.GroupNorm(32, c_prev)
        self.conv_out = nn.Conv2d(c_prev, 3, 3, padding=1)

    def forward(self, x: torch.Tensor, actions: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        c = torch.cat([self.action_emb(actions).flatten(1), self.noise_emb(sigma.log()[:, None] / 4)], dim=1)
        c = self.cond_mlp(c)
        h = self.conv_in(x)
        skips = []
        for blocks, ds in zip(self.down, self.downsample, strict=True):
            for b in blocks:
                h = b(h, c)
            skips.append(h)
            h = ds(h)
        for b in self.mid:
            h = b(h, c)
        for blocks, us in zip(self.up, self.upsample, strict=True):
            h = torch.cat([us(h), skips.pop()], dim=1)
            for b in blocks:
                h = b(h, c)
        return self.conv_out(nn.functional.silu(self.norm_out(h)))


def choisir_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchro(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def lot(batch: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    x = torch.randn(batch, 3 * (CONTEXTE + 1), TAILLE, TAILLE, device=device)
    actions = torch.randint(0, N_ACTIONS, (batch, CONTEXTE), device=device)
    sigma = torch.rand(batch, device=device) * 5 + 0.002
    cible = torch.randn(batch, 3, TAILLE, TAILLE, device=device)
    return x, actions, sigma, cible


def bench_entrainement(model, opt, device, dtype, batch: int, pas: int) -> tuple[float, float | None]:
    """Renvoie (pas par seconde, pic de mémoire GPU en Go)."""
    x, actions, sigma, cible = lot(batch, device)

    def un_pas() -> None:
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            perte = nn.functional.mse_loss(model(x, actions, sigma).float(), cible)
        opt.zero_grad(set_to_none=True)
        perte.backward()
        opt.step()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(3):  # échauffement (et compilation éventuelle)
        un_pas()
    synchro(device)
    t0 = time.perf_counter()
    for _ in range(pas):
        un_pas()
    synchro(device)
    debit = pas / (time.perf_counter() - t0)
    pic = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
    return debit, pic


@torch.no_grad()
def bench_inference(model, device, dtype, images: int, pas_euler: int = 3) -> float:
    """Renvoie le nombre d'images générées par seconde (batch 1, pas_euler appels au U-Net par image)."""
    model.eval()
    x, actions, sigma, _ = lot(1, device)

    def une_image() -> None:
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            for _ in range(pas_euler):
                model(x, actions, sigma)

    for _ in range(5):
        une_image()
    synchro(device)
    t0 = time.perf_counter()
    for _ in range(images):
        une_image()
    synchro(device)
    model.train()
    return images / (time.perf_counter() - t0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compile", action="store_true", help="tester aussi torch.compile (Linux/WSL seulement)")
    parser.add_argument("--quick", action="store_true", help="mesure courte, pour vérifier que le script tourne")
    args = parser.parse_args()

    device = choisir_device()
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32

    print(
        f"Python {platform.python_version()} · PyTorch {torch.__version__} · {platform.system()} {platform.release()}"
    )
    print(f"device : {device}")
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        print(f"GPU : {prop.name} · {prop.total_memory / 1e9:.1f} Go · CUDA {torch.version.cuda} · bf16 : {bf16}")
    else:
        print("ATTENTION : pas de GPU CUDA visible. Les chiffres ci-dessous ne valent pas pour le MSI.")

    model = UNet().to(device)
    if args.compile:
        model = torch.compile(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"U-Net de référence : {n_params / 1e6:.2f} M paramètres · précision {dtype}")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    pas = 5 if args.quick or device.type == "cpu" else 50
    # Sans GPU, seul un petit batch a du sens : il sert à vérifier que le script tourne.
    batches = [32, 64, 128, 256] if device.type == "cuda" and not args.quick else [8]
    print("\nEntraînement (forward + backward + AdamW) :")
    print(f"{'batch':>6} {'pas/s':>8} {'images/s':>9} {'VRAM (Go)':>10} {'100k pas':>9}")
    for batch in batches:
        try:
            debit, pic = bench_entrainement(model, opt, device, dtype, batch, pas)
        except torch.OutOfMemoryError:
            print(f"{batch:>6}  mémoire GPU insuffisante")
            break
        vram = f"{pic:.2f}" if pic is not None else "n/a"
        print(f"{batch:>6} {debit:>8.2f} {debit * batch:>9.0f} {vram:>10} {100_000 / debit / 3600:>8.1f}h")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fps = bench_inference(model, device, dtype, images=10 if args.quick or device.type == "cpu" else 100)
    print(f"\nInférence en conditions de jeu (batch 1, 3 pas d'Euler) : {fps:.1f} images/s (cible : 15)")


if __name__ == "__main__":
    main()
