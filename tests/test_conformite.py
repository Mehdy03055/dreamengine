"""Suite de conformité : tout jeu enregistré doit la passer (cahier des charges, §6.1)."""

import numpy as np
import pytest
from gymnasium import spaces
from pydantic import ValidationError

from dreamengine.games.registry import game_names, get_game_class, make

JEUX = game_names()


def _partie(game: str, seed: int, n_steps: int):
    """Joue n_steps actions tirées d'un générateur fixe, avec reset à chaque fin d'épisode."""
    env = make(game)
    rng = np.random.default_rng(1234)
    obs, _ = env.reset(seed=seed)
    trace = [obs]
    for _ in range(n_steps):
        obs, reward, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
        trace.append((obs, reward, terminated, truncated))
        if terminated or truncated:
            obs, _ = env.reset(seed=seed + 1)
            trace.append(obs)
    return trace


@pytest.mark.parametrize("game", JEUX)
def test_observation_rgb_64x64_uint8(game):
    env = make(game)
    obs, info = env.reset(seed=0)
    assert obs.shape == (64, 64, 3) and obs.dtype == np.uint8
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(0)
    assert obs.shape == (64, 64, 3) and obs.dtype == np.uint8
    assert np.array_equal(env.render(), obs)


@pytest.mark.parametrize("game", JEUX)
def test_actions_discretes_nommees(game):
    env = make(game)
    assert isinstance(env.action_space, spaces.Discrete)
    assert env.action_space.n == len(env.action_names) >= 2
    assert set(env.keymap.values()) <= set(range(env.action_space.n))


@pytest.mark.parametrize("game", JEUX)
def test_deterministe_a_seed_fixee(game):
    a, b = _partie(game, seed=7, n_steps=300), _partie(game, seed=7, n_steps=300)
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        if isinstance(x, tuple):
            assert np.array_equal(x[0], y[0]) and x[1:] == y[1:]
        else:
            assert np.array_equal(x, y)


@pytest.mark.parametrize("game", JEUX)
def test_seeds_differentes_donnent_des_parties_differentes(game):
    departs = {make(game).reset(seed=s)[0].tobytes() for s in range(10)}
    assert len(departs) > 1


@pytest.mark.parametrize("game", JEUX)
def test_recompenses_et_fins(game):
    env = make(game, {"max_steps": 50})
    rng = np.random.default_rng(0)
    for episode in range(20):
        env.reset(seed=episode)
        for t in range(1, 51):
            _, reward, terminated, truncated, info = env.step(int(rng.integers(env.action_space.n)))
            assert reward in (-1.0, 0.0, 1.0)
            assert not (terminated and truncated)
            assert truncated == (t == 50 and not terminated)
            assert info["steps"] == t
            if terminated or truncated:
                break
        with pytest.raises(RuntimeError):
            env.step(0)


@pytest.mark.parametrize("game", JEUX)
def test_mille_pas_aleatoires_sans_erreur(game):
    trace = _partie(game, seed=3, n_steps=1000)
    assert len(trace) > 1000


@pytest.mark.parametrize("game", JEUX)
def test_heuristique_renvoie_une_action_valide(game):
    env = make(game)
    env.reset(seed=0)
    for _ in range(100):
        action = env.heuristic_action()
        assert env.action_space.contains(action)
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()


@pytest.mark.parametrize("game", JEUX)
def test_parametre_inconnu_rejete(game):
    with pytest.raises(ValidationError):
        make(game, {"vitesse_magique": 3})


@pytest.mark.parametrize("game", JEUX)
def test_action_hors_limites_rejetee(game):
    env = make(game)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="action invalide"):
        env.step(env.action_space.n)


def test_jeu_inconnu():
    with pytest.raises(KeyError, match="jeux disponibles"):
        get_game_class("tetris")


@pytest.mark.parametrize("game", JEUX)
def test_les_vraies_images_ont_une_structure_valide(game):
    env = make(game)
    if env.frame_is_valid(env.reset(seed=0)[0]) is None:
        pytest.skip("ce jeu ne fournit pas de lecture de structure")
    rng = np.random.default_rng(0)
    for episode in range(10):
        obs, _ = env.reset(seed=episode)
        assert env.frame_is_valid(obs)
        done = False
        while not done:
            policy = env.heuristic_action() if episode % 2 else int(rng.integers(env.action_space.n))
            obs, _, terminated, truncated, _ = env.step(policy)
            assert env.frame_is_valid(obs), (episode, env.steps)
            done = terminated or truncated


@pytest.mark.parametrize("game", JEUX)
def test_images_degradees_invalides(game):
    env = make(game)
    obs, _ = env.reset(seed=0)
    if env.frame_is_valid(obs) is None:
        pytest.skip("ce jeu ne fournit pas de lecture de structure")
    for _ in range(30):
        obs, *_ = env.step(env.heuristic_action())
    decalages = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
    flou = sum(np.roll(obs.astype(float), d, (0, 1)) for d in decalages) / len(decalages)
    bruit = np.clip(obs + np.random.default_rng(0).normal(0, 60, obs.shape), 0, 255)
    assert not env.frame_is_valid(flou.astype(np.uint8))
    assert not env.frame_is_valid(bruit.astype(np.uint8))
    assert not env.frame_is_valid(np.zeros_like(obs))
