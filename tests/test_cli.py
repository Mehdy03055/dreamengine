from typer.testing import CliRunner

from dreamengine.cli import app

runner = CliRunner()

COMMANDES = ["human", "record", "train", "play", "agent", "eval", "compare", "export", "download"]


def test_help_liste_toutes_les_commandes():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for commande in COMMANDES:
        assert commande in result.output


def test_commande_future_refuse_proprement():
    result = runner.invoke(app, ["compare", "--game", "snake"])
    assert result.exit_code == 2
    assert "semaine 4" in result.output
