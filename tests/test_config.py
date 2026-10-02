import pytest
from pydantic import ValidationError

from dreamengine.config import CONFIGS_DIR, Config, config_path, load_config


@pytest.mark.parametrize("game", ["snake", "breakout"])
def test_les_configs_du_depot_se_chargent(game):
    cfg = load_config(config_path(game))
    assert cfg.game.name == game
    assert cfg.collect.transitions == 1_000_000
    assert cfg.collect.mix.as_dict() == {"random": 0.4, "heuristic": 0.4, "noisy": 0.2}


def test_cle_inconnue_rejetee(tmp_path):
    path = tmp_path / "faux.yaml"
    path.write_text("game: {name: snake}\ncollect: {transitionz: 10}\n")
    with pytest.raises(ValidationError, match="transitionz"):
        load_config(path)


def test_melange_qui_ne_somme_pas_a_un_rejete():
    with pytest.raises(ValidationError, match="sommer à 1"):
        Config.model_validate({"game": {"name": "snake"}, "collect": {"mix": {"random": 0.5}}})


def test_jeu_sans_config():
    with pytest.raises(FileNotFoundError, match="tetris"):
        config_path("tetris")


def test_dossier_configs_du_depot():
    assert (CONFIGS_DIR / "snake.yaml").exists()


@pytest.mark.parametrize("game", ["snake", "breakout"])
def test_les_parametres_de_jeu_des_configs_sont_valides(game):
    from dreamengine.games.registry import make

    cfg = load_config(config_path(game))
    env = make(cfg.game.name, cfg.game.params)
    assert env.params.max_steps == 1000
