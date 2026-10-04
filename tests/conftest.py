import jeu_factice  # noqa: F401  (enregistre le jeu « factice » avant la collecte des tests)
import pytest  # noqa: E402

CONFIG_PETITE = (
    "game: {name: snake}\n"
    "world_model: {channels: [8, 8], depths: [1, 1], cond: 16, batch_size: 4, num_workers: 0, "
    "eval_every: 100, ckpt_every: 100}\n"
    "reward_end: {channels: [8, 8], depths: [1, 1], cond: 16, lstm: 32, batch_size: 4, num_workers: 0, "
    "seq_len: 6, val_segments: 10}\n"
    "agent: {channels: [8, 8, 8, 8], lstm: 32}\n"
)


@pytest.fixture(scope="session")
def petit_run(tmp_path_factory):
    """Données de Snake, et un world model et un modèle récompense/fin minuscules, sans mesure de dérive."""
    from typer.testing import CliRunner

    from dreamengine.cli import app

    runs = tmp_path_factory.mktemp("runs")
    cfg = runs / "snake.yaml"
    cfg.write_text(CONFIG_PETITE)
    commun = ["--game", "snake", "--runs-dir", str(runs)]
    etapes = [
        ["record", *commun, "--transitions", "2000", "--workers", "1"],
        ["train", *commun, "--config", str(cfg), "--only", "world_model", "--steps", "2"],
        ["train", *commun, "--config", str(cfg), "--only", "reward_end", "--reward-steps", "2"],
    ]
    for args in etapes:
        resultat = CliRunner().invoke(app, args)
        assert resultat.exit_code == 0, resultat.output
    return runs, cfg
