import numpy as np
import torch

from dreamengine.config import DiffusionSection
from dreamengine.world_model.diffusion import Denoiser, to_unit
from dreamengine.world_model.dream import DreamEnv, replay
from dreamengine.world_model.reward_end import RewardEndModel
from dreamengine.world_model.unet import DenoiserNet


def modeles():
    torch.manual_seed(0)
    net = DenoiserNet(num_actions=5, channels=[8, 8], depths=[1, 1], cond=16)
    torch.nn.init.normal_(net.conv_out.weight, std=0.1)
    return Denoiser(net, DiffusionSection()), RewardEndModel(5, [8, 8], [1, 1], 16, 32)


def depart(b=2, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (b, 4, 64, 64, 3), dtype=np.uint8), rng.integers(0, 5, (b, 3))


def test_formes_et_glissement_du_contexte():
    denoiser, reward_end = modeles()
    env = DreamEnv(denoiser, reward_end, torch.device("cpu"))
    frames, actions = depart()
    derniere = env.reset(frames, actions)
    assert torch.equal(derniere, torch.from_numpy(frames[:, -1]))
    ctx_avant = env.ctx.clone()
    obs, recompense, fin = env.step([1, 4])
    assert obs.shape == (2, 64, 64, 3) and obs.dtype == torch.uint8
    assert recompense.shape == (2,) and set(recompense.tolist()) <= {-1, 0, 1}
    assert fin.dtype == torch.bool
    assert torch.equal(env.ctx[:, :3], ctx_avant[:, 1:])
    assert torch.equal(env.ctx[:, 3], to_unit(obs.permute(0, 3, 1, 2)))
    assert env.prev_actions.tolist() == [[*actions[0, 1:], 1], [*actions[1, 1:], 4]]


def test_memoire_du_modele_recompense_suit_les_pas():
    denoiser, reward_end = modeles()
    env = DreamEnv(denoiser, reward_end, torch.device("cpu"))
    frames, actions = depart(b=1)
    env.reset(frames, actions)
    images, acts = [to_unit(torch.from_numpy(frames[0]).permute(0, 3, 1, 2))], list(actions[0])
    for a in (2, 3, 0):
        obs, *_ = env.step([a])
        acts.append(a)
        images.append(to_unit(obs.permute(0, 3, 1, 2)))
    images = torch.cat([images[0], *images[1:]])[None]  # 4 + 3 images
    logits_seq, _, state_seq = reward_end(images[:, :-1], torch.tensor([acts]), images[:, 1:])
    assert torch.allclose(env.state[0], state_seq[0], atol=1e-5)


def test_reves_en_parallele_independants():
    denoiser, _ = modeles()
    frames, actions = depart()
    sorties = []
    for autre_action in (0, 3):
        env = DreamEnv(denoiser, None, torch.device("cpu"))
        env.reset(frames, actions)
        torch.manual_seed(7)
        sorties.append(env.step([1, autre_action])[0])
    assert torch.equal(sorties[0][0], sorties[1][0])  # le rêve 0 ne dépend pas de l'action du rêve 1
    assert not torch.equal(sorties[0][1], sorties[1][1])


def test_rejouer_des_actions():
    denoiser, _ = modeles()
    frames, _ = depart()
    actions = np.random.default_rng(0).integers(0, 5, (2, 3 + 5))
    reve = replay(DreamEnv(denoiser, None, torch.device("cpu")), frames, actions, horizon=5)
    assert reve.shape == (2, 5, 64, 64, 3) and reve.dtype == np.uint8


def test_passes_supplementaires_apres_un_evenement():
    denoiser, reward_end = modeles()
    frames, actions = depart()
    env = DreamEnv(denoiser, reward_end, torch.device("cpu"), sampling_steps=2, event_steps=7)
    appels = []
    generer = env._generer

    def espion(ctx, actions4, steps):
        appels.append((len(ctx), steps))
        return generer(ctx, actions4, steps)

    env._generer = espion
    head = reward_end.head[-1]
    for classe, attendu in ((1, [(2, 2)]), (2, [(2, 2), (2, 7)])):  # 1 : « 0 point » ; 2 : « +1 » prédit
        torch.nn.init.zeros_(head.weight)
        with torch.no_grad():
            head.bias.zero_()
            head.bias[classe] = 10.0
        appels.clear()
        env.reset(frames, actions)
        _, recompense, _ = env.step([1, 2])
        assert appels == attendu
        assert recompense.tolist() == [classe - 1] * 2


def test_accepte_des_tenseurs_sans_passer_par_numpy(monkeypatch):
    # Sur le GPU, convertir un tenseur en tableau numpy échoue : on simule ce cas sur le processeur.
    denoiser, reward_end = modeles()
    env = DreamEnv(denoiser, reward_end, torch.device("cpu"))
    frames, actions = depart()
    frames_t, actions_t = torch.from_numpy(frames), torch.from_numpy(actions)

    def interdit(*_, **__):
        raise TypeError("can't convert cuda:0 device type tensor to numpy")

    monkeypatch.setattr(torch.Tensor, "__array__", interdit)
    env.reset(frames_t, actions_t)
    obs, recompense, fin = env.step(torch.tensor([1, 4]))
    assert obs.shape == (2, 64, 64, 3)


def espionner(env):
    appels, generer = [], env._generer

    def espion(ctx, actions4, steps):
        appels.append((len(ctx), steps))
        return generer(ctx, actions4, steps)

    env._generer = espion
    return appels


def forcer_prediction(reward_end, classe_recompense, fin):
    head = reward_end.head[-1]
    torch.nn.init.zeros_(head.weight)
    with torch.no_grad():
        head.bias.zero_()
        head.bias[classe_recompense] = 10.0
        head.bias[3 + int(fin)] = 10.0


def test_les_parties_finies_ne_sont_plus_generees():
    denoiser, reward_end = modeles()
    forcer_prediction(reward_end, 2, fin=False)  # +1 prédit partout
    env = DreamEnv(denoiser, reward_end, torch.device("cpu"), sampling_steps=2, event_steps=7)
    appels = espionner(env)
    frames, actions = depart(b=3)
    env.reset(frames, actions)
    obs, recompense, fin = env.step([1, 2, 3], actifs=[True, False, True])
    assert appels == [(2, 2), (2, 7)]  # seules les 2 parties en cours sont générées, puis regénérées
    assert torch.equal(obs[1], torch.from_numpy(frames[1, -1]))  # image figée
    assert recompense.tolist() == [1, 0, 1] and fin.tolist() == [False, False, False]
    appels.clear()
    env.step([0, 0, 0], actifs=[False, False, False])
    assert appels == []


def test_pas_de_passes_en_plus_quand_la_partie_finit():
    denoiser, reward_end = modeles()
    forcer_prediction(reward_end, 0, fin=True)  # -1 et fin de partie prédits partout
    env = DreamEnv(denoiser, reward_end, torch.device("cpu"), sampling_steps=2, event_steps=7)
    appels = espionner(env)
    frames, actions = depart()
    env.reset(frames, actions)
    _, recompense, fin = env.step([1, 2], actifs=[True, True])
    assert appels == [(2, 2)]  # l'image de fin n'est pas regénérée : la partie s'arrête là
    assert recompense.tolist() == [-1, -1] and fin.tolist() == [True, True]
    appels.clear()
    env.reset(frames, actions)
    env.step([1, 2])  # sans `actifs` (mesure de la dérive, dream play) : comportement inchangé
    assert appels == [(2, 2), (2, 7)]
