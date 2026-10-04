"""Règle stricte du cahier des charges (§6.6) : pendant `dream agent`, l'agent ne touche jamais au vrai jeu.

Tout appel à `reset` ou `step` d'un vrai jeu (et à leur logique interne) est intercepté : il est noté,
puis il échoue. Le test vérifie à la fois que la commande réussit et qu'aucun appel n'a été noté,
au cas où une erreur serait avalée quelque part.
"""

import contextlib

import pytest
from typer.testing import CliRunner

from dreamengine.cli import app
from dreamengine.games.base import DreamGame
from dreamengine.games.registry import game_names, get_game_class, make

INTERDITES = ("reset", "step", "_reset_state", "_step_state")


class AppelAuVraiJeu(RuntimeError):
    pass


@pytest.fixture
def vrai_jeu_interdit(monkeypatch):
    appels = []
    for cls in {DreamGame, *(get_game_class(n) for n in game_names())}:
        for nom in INTERDITES:
            if nom in vars(cls):

                def interdit(self, *args, _nom=f"{cls.__name__}.{nom}", **kwargs):
                    appels.append(_nom)
                    raise AppelAuVraiJeu(f"le vrai jeu a été appelé : {_nom}")

                monkeypatch.setattr(cls, nom, interdit)
    return appels


def test_dream_agent_n_appelle_jamais_le_vrai_jeu(petit_run, vrai_jeu_interdit):
    runs, cfg = petit_run
    args = ["agent", "--game", "snake", "--config", str(cfg), "--runs-dir", str(runs), "--steps", "3"]
    result = CliRunner().invoke(app, [*args, "--restart", "--device", "cpu"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Agent : 3 mises à jour (objectif)" in result.output
    assert vrai_jeu_interdit == []


def test_controle_le_garde_fou_intercepte_bien_le_vrai_jeu(vrai_jeu_interdit):
    for nom in game_names():
        env = make(nom)
        with pytest.raises(AppelAuVraiJeu):
            env.reset(seed=0)
        with pytest.raises(AppelAuVraiJeu):
            env.step(0)
    assert len(vrai_jeu_interdit) == 2 * len(game_names())


def test_controle_un_appel_cache_au_vrai_jeu_ferait_echouer_le_test(petit_run, vrai_jeu_interdit, monkeypatch):
    import dreamengine.agent.train as module

    imaginer = module.imaginer

    def imaginer_qui_triche(agent, env, frames, actions, horizon):
        with contextlib.suppress(AppelAuVraiJeu):
            make("snake").reset(seed=0)  # un appel au vrai jeu, et son erreur avalée
        return imaginer(agent, env, frames, actions, horizon)

    monkeypatch.setattr(module, "imaginer", imaginer_qui_triche)
    runs, cfg = petit_run
    args = ["agent", "--game", "snake", "--config", str(cfg), "--runs-dir", str(runs), "--steps", "1"]
    result = CliRunner().invoke(app, [*args, "--restart", "--device", "cpu"])
    assert result.exit_code == 0
    assert vrai_jeu_interdit == ["DreamGame.reset"]  # le garde-fou l'a vu malgré l'erreur avalée
