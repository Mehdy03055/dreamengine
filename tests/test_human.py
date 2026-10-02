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
    run_human(make(game), fps=200, scale=2, seed=0, gif=gif, max_frames=20)
    with Image.open(gif) as img:
        assert img.size == (256, 256)
        assert img.n_frames >= 2


def test_jeu_inconnu_message_clair():
    result = CliRunner().invoke(app, ["human", "--game", "tetris"])
    assert result.exit_code != 0
    assert "tetris" in result.output
