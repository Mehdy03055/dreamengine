import json

from typer.testing import CliRunner

from dreamengine.cli import app
from dreamengine.data.storage import EpisodeIndex

runner = CliRunner()


def collecter(runs_dir, n=3000, workers=2, game="snake"):
    args = ["record", "--game", game, "--runs-dir", str(runs_dir), "--transitions", str(n), "--workers", str(workers)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return result.output


def test_petite_collecte(tmp_path):
    sortie = collecter(tmp_path)
    index = EpisodeIndex.load(tmp_path / "snake" / "data", "snake")
    s = index.summary()
    assert 3000 <= s["transitions"] < 3000 + 2 * 1000
    assert {e["id"].split("-")[1] for e in index.episodes} == {"00", "01"}
    assert set(s["par_politique"]) == {"random", "heuristic", "noisy"}
    assert all((tmp_path / "snake" / "data" / e["file"]).exists() for e in index.episodes)
    assert "transitions/s" in sortie and "heuristic" in sortie and "Score accumulé" in sortie


def test_relancer_ajoute_une_session(tmp_path):
    collecter(tmp_path, n=1000)
    collecter(tmp_path, n=1000)
    index = EpisodeIndex.load(tmp_path / "snake" / "data", "snake")
    assert {e["id"][:3] for e in index.episodes} == {"000", "001"}


def test_collecte_reproductible(tmp_path):
    collecter(tmp_path / "a", n=1500, game="breakout")
    collecter(tmp_path / "b", n=1500, game="breakout")
    a = json.loads((tmp_path / "a/breakout/data/index.json").read_text())
    b = json.loads((tmp_path / "b/breakout/data/index.json").read_text())
    assert a == b
