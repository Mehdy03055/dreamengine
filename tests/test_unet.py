import torch

from dreamengine.world_model.unet import DenoiserNet

B = 2


def entrees(n_actions=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(B, 3, 64, 64, generator=g),
        torch.randn(B, generator=g),
        torch.randn(B, 12, 64, 64, generator=g),
        torch.randint(0, n_actions, (B, 4), generator=g),
        torch.rand(B, generator=g),
    )


def reseau_actif(**kw):
    torch.manual_seed(0)
    net = DenoiserNet(num_actions=5, **kw)
    torch.nn.init.normal_(net.conv_out.weight, std=0.1)  # sinon la sortie est nulle à l'initialisation
    return net


def test_formes_et_taille():
    net = DenoiserNet(num_actions=5)
    n_params = sum(p.numel() for p in net.parameters())
    assert 3.5e6 < n_params < 4.5e6  # environ 4 M, comme DIAMOND sur Atari
    assert net(*entrees()).shape == (B, 3, 64, 64)


def test_sortie_nulle_a_l_initialisation():
    assert torch.equal(DenoiserNet(num_actions=5)(*entrees()), torch.zeros(B, 3, 64, 64))


def test_la_sortie_depend_des_actions_du_contexte_et_du_bruit():
    net = reseau_actif(channels=[16, 16], depths=[1, 1], cond=32)
    noisy, c_noise, ctx, actions, c_ctx = entrees()
    ref = net(noisy, c_noise, ctx, actions, c_ctx)
    assert not torch.allclose(ref, net(noisy, c_noise, ctx, (actions + 1) % 5, c_ctx))
    assert not torch.allclose(ref, net(noisy, c_noise, ctx + 1, actions, c_ctx))
    assert not torch.allclose(ref, net(noisy, c_noise + 1, ctx, actions, c_ctx))
    assert not torch.allclose(ref, net(noisy, c_noise, ctx, actions, c_ctx + 0.5))


def test_nombre_d_actions_du_jeu():
    net = reseau_actif(channels=[16, 16], depths=[1, 1], cond=32)
    net3 = DenoiserNet(num_actions=3, channels=[16, 16], depths=[1, 1], cond=32)
    assert net.action_emb.num_embeddings == 5 and net3.action_emb.num_embeddings == 3
