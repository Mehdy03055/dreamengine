import torch

from dreamengine.agent.actor_critic import ActorCritic, build_actor_critic
from dreamengine.config import Config


def agent(num_actions=5):
    torch.manual_seed(0)
    return ActorCritic(num_actions, channels=[8, 8, 16, 16], lstm=32)


def images(b, t=None):
    forme = (b, 3, 64, 64) if t is None else (b, t, 3, 64, 64)
    return torch.rand(forme) * 2 - 1


def test_formes():
    ac = agent()
    logits, valeur, (h, c) = ac(images(3), ac.initial_state(3, torch.device("cpu")))
    assert logits.shape == (3, 5) and valeur.shape == (3,)
    assert h.shape == c.shape == (3, 32)


def test_taille_par_defaut_comme_diamond():
    ac = build_actor_critic(Config.model_validate({"game": {"name": "snake"}}), 5)
    assert ac.lstm.input_size == 64 * 4 * 4 and ac.lstm.hidden_size == 512


def test_au_depart_toutes_les_touches_sont_equiprobables():
    ac = agent()
    logits, valeur, _ = ac(images(4), ac.initial_state(4, torch.device("cpu")))
    probas = logits.softmax(-1)
    assert torch.allclose(probas, torch.full_like(probas, 1 / 5))
    assert torch.equal(valeur, torch.zeros(4))


def test_la_memoire_repart_de_zero_a_chaque_partie():
    ac = agent()
    torch.nn.init.normal_(ac.actor.weight)
    obs = images(2, 6)
    premiere = ac(obs[:, 0], ac.initial_state(2, torch.device("cpu")))[0]
    etat = ac.burn_in(obs)  # une partie de 6 images, puis une nouvelle partie
    apres = ac(obs[:, 0], ac.initial_state(2, torch.device("cpu")))[0]
    sans_remise_a_zero = ac(obs[:, 0], etat)[0]
    assert torch.equal(premiere, apres)
    assert not torch.allclose(premiere, sans_remise_a_zero)


def test_pas_a_pas_identique_a_d_un_coup():
    ac = agent()
    obs = images(2, 5)
    etat_un_coup = ac.burn_in(obs)
    etat = ac.burn_in(obs[:, :2])
    etat = ac.burn_in(obs[:, 2:], etat)
    assert all(torch.allclose(a, b) for a, b in zip(etat_un_coup, etat, strict=True))


def test_le_nombre_de_touches_vient_du_jeu():
    assert agent(num_actions=3)(images(1), agent(3).initial_state(1, torch.device("cpu")))[0].shape == (1, 3)


def test_memoire_glissante_assez_longue_identique_a_la_memoire_continue():
    from dreamengine.agent.actor_critic import Joueur

    ac = agent()
    torch.nn.init.normal_(ac.actor.weight)
    obs = images(2, 8)
    continu, glissant, court = Joueur(ac, 0), Joueur(ac, 100), Joueur(ac, 4)
    for j in (continu, glissant, court):
        j.debut(obs[:, 0])
    differe = False
    for t in range(8):
        a, b, c = continu.logits(obs[:, t]), glissant.logits(obs[:, t]), court.logits(obs[:, t])
        assert torch.allclose(a, b, atol=1e-5), t  # fenêtre jamais tronquée : même calcul
        differe |= not torch.allclose(a, c, atol=1e-5)
    assert differe  # fenêtre de 4 images : la mémoire oublie le début de la partie
    assert court.fenetre.shape[1] == 3


def test_debut_de_partie_comme_a_l_entrainement():
    from dreamengine.agent.actor_critic import Joueur

    ac = agent()
    torch.nn.init.normal_(ac.actor.weight)
    obs = images(2, 1)[:, 0]
    attendu = ac(obs, ac.burn_in(obs[:, None].expand(-1, 3, -1, -1, -1)))[0]  # contexte : 1re image répétée
    for m in (0, 4, 16):
        j = Joueur(ac, m)
        j.debut(obs)
        assert torch.allclose(j.logits(obs), attendu, atol=1e-5), m
