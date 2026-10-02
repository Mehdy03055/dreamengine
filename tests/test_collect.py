import numpy as np
import pytest

from dreamengine.data.collect import MixScheduler, choose_action, run_episode
from dreamengine.games.registry import make

MIX = {"random": 0.4, "heuristic": 0.4, "noisy": 0.2}


def scores(game: str, policy: str, n: int = 20) -> np.ndarray:
    env, rng = make(game), np.random.default_rng(0)
    return np.array([run_episode(env, policy, seed=s, rng=rng, epsilon=0.3).score for s in range(n)])


@pytest.mark.parametrize("game", ["snake", "breakout"])
def test_l_heuristique_bat_nettement_l_aleatoire(game):
    heuristique, aleatoire = scores(game, "heuristic"), scores(game, "random")
    # Écart net : la partie heuristique médiane bat la meilleure partie aléatoire.
    assert heuristique.mean() > aleatoire.mean() + 5
    assert np.median(heuristique) > aleatoire.max()


def test_l_heuristique_bruitee_est_entre_les_deux():
    bruitee = scores("snake", "noisy")
    assert scores("snake", "random").mean() < bruitee.mean() < scores("snake", "heuristic").mean()


def test_episode_coherent():
    env = make("snake")
    ep = run_episode(env, "random", seed=3, rng=np.random.default_rng(0), epsilon=0.3)
    assert ep.frames.shape == (len(ep) + 1, 64, 64, 3) and ep.frames.dtype == np.uint8
    assert ep.actions.dtype == np.uint8 and ep.rewards.dtype == np.int8
    assert ep.terminated[-1] or ep.truncated[-1]
    assert not (ep.terminated[:-1].any() or ep.truncated[:-1].any())


def test_episode_reproductible():
    a = run_episode(make("breakout"), "noisy", seed=5, rng=np.random.default_rng(1), epsilon=0.3)
    b = run_episode(make("breakout"), "noisy", seed=5, rng=np.random.default_rng(1), epsilon=0.3)
    assert np.array_equal(a.frames, b.frames) and np.array_equal(a.actions, b.actions)


def test_politique_inconnue():
    env = make("snake")
    env.reset(seed=0)
    with pytest.raises(ValueError, match="politique inconnue"):
        choose_action(env, "geniale", np.random.default_rng(0), 0.3)


def test_melange_compte_en_transitions():
    # Longueurs d'épisode très différentes selon la politique, comme dans Snake.
    rng = np.random.default_rng(0)
    longueur = {"random": lambda: rng.integers(5, 30), "heuristic": lambda: rng.integers(200, 1000)}
    longueur["noisy"] = lambda: rng.integers(30, 300)
    mix = MixScheduler(MIX)
    while mix.total < 1_000_000:
        p = mix.next_policy()
        mix.add(p, int(longueur[p]()))
    for p, part in mix.shares().items():
        assert part == pytest.approx(MIX[p], abs=0.02), p


def test_melange_reel_sur_snake():
    env, rng, mix = make("snake"), np.random.default_rng(0), MixScheduler(MIX)
    while mix.total < 30_000:
        p = mix.next_policy()
        mix.add(p, len(run_episode(env, p, seed=mix.total, rng=rng, epsilon=0.3)))
    for p, part in mix.shares().items():
        assert part == pytest.approx(MIX[p], abs=0.04), p
