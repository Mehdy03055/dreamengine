import pytest
import torch

from dreamengine.config import DiffusionSection
from dreamengine.world_model.diffusion import Denoiser, build_sigmas, sample, to_uint8, to_unit
from dreamengine.world_model.unet import DenoiserNet

PETIT = {"channels": [16, 16], "depths": [1, 1], "cond": 32}


def denoiser(**cfg):
    torch.manual_seed(0)
    return Denoiser(DenoiserNet(num_actions=5, **PETIT), DiffusionSection(**cfg))


def lot(b=4, seed=0, taille=64):
    g = torch.Generator().manual_seed(seed)
    ctx = torch.rand(b, 4, 3, taille, taille, generator=g) * 2 - 1
    cible = torch.rand(b, 3, taille, taille, generator=g) * 2 - 1
    return ctx, torch.randint(0, 5, (b, 4), generator=g), cible


def test_conversion_pixels_aller_retour():
    pixels = torch.arange(256, dtype=torch.uint8)
    assert torch.equal(to_uint8(to_unit(pixels)), pixels)
    assert to_unit(pixels).min() == -1 and to_unit(pixels).max() == 1


def test_preconditionnement_edm():
    d = denoiser(sigma_offset_noise=0.0)
    sigma = torch.tensor([0.002, 0.5, 5.0])
    c_in, c_out, c_skip, c_noise = d.conditioners(sigma)
    sd = 0.5
    assert torch.allclose(c_in, 1 / (sigma**2 + sd**2).sqrt())
    assert torch.allclose(c_skip, sd**2 / (sigma**2 + sd**2))
    assert torch.allclose(c_out, sigma * sd / (sigma**2 + sd**2).sqrt())
    assert torch.allclose(c_noise, sigma.log() / 4)
    # Sans bruit, le dénoiseur rend son entrée : c_skip -> 1, c_out -> 0.
    assert c_skip[0] == pytest.approx(1, abs=1e-4) and c_out[0] == pytest.approx(0, abs=1e-2)


def test_calendrier_de_karras():
    s = build_sigmas(3, 0.002, 5.0, 7.0)
    assert len(s) == 4 and s[-1] == 0
    assert s[0].item() == pytest.approx(5.0, rel=1e-4) and s[2].item() == pytest.approx(0.002, rel=1e-4)
    assert (s[1:] < s[:-1]).all()


def test_echantillonneur_avec_un_denoiseur_parfait():
    class Oracle(Denoiser):
        def denoise(self, noisy, sigma, context, actions, sigma_ctx, quantize=True):
            return self.cible

    oracle = Oracle(DenoiserNet(num_actions=5, **PETIT), DiffusionSection())
    ctx, actions, cible = lot()
    oracle.cible = cible
    for steps in (1, 3, 10):
        for churn in (0.0, 0.4):  # le hasard ajouté en route ne change pas le point d'arrivée
            assert torch.allclose(sample(oracle, ctx, actions, steps=steps, churn=churn), cible, atol=1e-5)


def test_echantillon_forme_et_bornes():
    ctx, actions, _ = lot()
    x = sample(denoiser(), ctx, actions, ctx_noise=0.1)
    assert x.shape == (4, 3, 64, 64)
    assert x.min() >= -1 and x.max() <= 1  # la dernière étape rend l'estimation quantifiée


def test_perte_et_gradient():
    d = denoiser()
    ctx, actions, cible = lot()
    perte = d.loss(ctx, actions, cible)
    perte.backward()
    assert perte.isfinite()
    assert all(p.grad is not None for p in d.net.parameters() if p.requires_grad)


def test_apprend_une_tache_simple():
    """Cible = dernière image du contexte : le réseau doit apprendre à la recopier."""
    d = denoiser(ctx_noise_max=0.0)
    ctx, actions, _ = lot(b=8, taille=16)
    cible = ctx[:, -1]

    def perte_a_graine_fixe():
        torch.manual_seed(123)
        with torch.no_grad():
            return sum(d.loss(ctx, actions, cible).item() for _ in range(10)) / 10

    avant = perte_a_graine_fixe()
    opt = torch.optim.Adam(d.parameters(), lr=3e-3)
    for _ in range(200):
        perte = d.loss(ctx, actions, cible)
        opt.zero_grad()
        perte.backward()
        opt.step()
    assert perte_a_graine_fixe() < 0.5 * avant
