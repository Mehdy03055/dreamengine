from typer.testing import CliRunner

from dreamengine.cli import app

runner = CliRunner()

COMMANDES = ["human", "record", "train", "play", "agent", "eval", "compare", "export", "download"]


def test_help_liste_toutes_les_commandes():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for commande in COMMANDES:
        assert commande in result.output


def test_compare_sans_world_model_refuse_proprement(tmp_path):
    result = runner.invoke(app, ["compare", "--game", "snake", "--runs-dir", str(tmp_path)])
    assert result.exit_code != 0
    assert "dream download" in result.output
