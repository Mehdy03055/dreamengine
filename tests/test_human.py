import os

import pytest
from PIL import Image
from typer.testing import CliRunner

from dreamengine.cli import app
from dreamengine.games.registry import make

os.environ["SDL_VIDEODRIVER"] = "dummy"  # pas de fenêtre réelle pendant les tests
os.environ["SDL_AUDIODRIVER"] = "dummy"

from dreamengine.human import run_human  # noqa: E402


@pytest.mark.parametrize("game", ["snake", "breakout"])
def test_boucle_de_jeu_et_gif(game, tmp_path):
    gif = tmp_path / "partie.gif"
    run_human(make(game), fps=200, scale=2, seed=0, gif=gif, max_frames=20, pause_au_depart=False)
    with Image.open(gif) as img:
        assert img.size == (256, 256)
        assert img.n_frames >= 2


def test_la_partie_attend_une_premiere_touche():
    env = make("snake")
    run_human(env, fps=200, scale=2, seed=0, max_frames=10)
    assert env.steps == 0


def test_jeu_inconnu_message_clair():
    result = CliRunner().invoke(app, ["human", "--game", "tetris"])
    assert result.exit_code != 0
    assert "tetris" in result.output
