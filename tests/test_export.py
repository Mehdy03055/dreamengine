import tarfile

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from dreamengine.cli import app
from dreamengine.export import exporter, sha256, telecharger
from dreamengine.games.registry import make
from dreamengine.play.server import DreamSession, departs_jeu
from dreamengine.world_model.dream import DreamEnv

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def archive(petit_run, tmp_path_factory):
    runs, cfg = petit_run
    dist = tmp_path_factory.mktemp("dist")
    args = [
        "agent",
        "--game",
        "snake",
        "--config",
        str(cfg),
        "--runs-dir",
        str(runs),
        "--steps",
        "1",
        "--device",
        "cpu",
    ]
    assert CliRunner().invoke(app, args).exit_code == 0  # un agent à exporter, s'il n'existe pas déjà
    return exporter(runs / "snake", dist / "snake.tar.gz")


def test_archive_ne_contient_que_les_poids_utiles(archive):
    assert archive["fichiers"] == ["agent/best.pt", "reward_end/checkpoint.pt", "world_model/checkpoint.pt"]
    with tarfile.open(archive["archive"]) as tar:
        wm = torch.load(tar.extractfile("world_model/checkpoint.pt"), weights_only=False)
    assert set(wm) == {"step", "ema", "config", "num_actions"}  # ni poids d'entraînement, ni optimiseur
    assert archive["sha256"] == sha256(archive["archive"])


def test_meme_contenu_meme_empreinte(petit_run, archive, tmp_path):
    runs, _ = petit_run
    assert exporter(runs / "snake", tmp_path / "bis.tar.gz")["sha256"] == archive["sha256"]


def test_telecharger_puis_jouer_sans_donnees(archive, tmp_path):
    run = tmp_path / "snake"
    noms = telecharger(archive["archive"].as_uri(), archive["sha256"], run)
    assert "world_model/checkpoint.pt" in noms and not (run / "data").exists()
    dream = DreamEnv.from_run(run, CPU)
    session = DreamSession(dream, departs_jeu(lambda: make("snake")), n_actions=5, seed=0)
    assert session.reset().shape == (64, 64, 3)
    assert session.step(1).shape == (64, 64, 3)


def test_empreinte_fausse_refusee(archive, tmp_path):
    with pytest.raises(ValueError, match="empreinte"):
        telecharger(archive["archive"].as_uri(), "0" * 64, tmp_path / "snake")
    assert not (tmp_path / "snake" / "world_model").exists()


def test_reprendre_l_entrainement_depuis_des_poids_telecharges_est_refuse(petit_run, archive, tmp_path):
    from dreamengine.config import load_config
    from dreamengine.data.dataset import build_cache
    from dreamengine.data.storage import EpisodeIndex
    from dreamengine.world_model.train import train_world_model

    runs, cfg_path = petit_run
    telecharger(archive["archive"].as_uri(), archive["sha256"], tmp_path / "snake")
    cache = build_cache(EpisodeIndex.load(runs / "snake" / "data", "snake"))
    with pytest.raises(ValueError, match="--restart"):
        train_world_model(load_config(cfg_path), 5, cache, tmp_path / "snake" / "world_model", CPU, steps=3)


def test_commandes_export_et_download(petit_run, archive, tmp_path):
    runs, cfg_path = petit_run
    sortie = CliRunner().invoke(app, ["export", "--game", "snake", "--runs-dir", str(runs), "--out", str(tmp_path)])
    assert sortie.exit_code == 0 and archive["sha256"] in sortie.output
    cfg = tmp_path / "snake.yaml"
    commun = ["download", "--game", "snake", "--config", str(cfg), "--runs-dir", str(tmp_path / "runs")]
    cfg.write_text(cfg_path.read_text())
    assert "pas encore de poids" in CliRunner().invoke(app, commun).output
    cfg.write_text(
        cfg_path.read_text() + f"weights: {{url: '{archive['archive'].as_uri()}', sha256: {archive['sha256']}}}\n"
    )
    resultat = CliRunner().invoke(app, commun)
    assert resultat.exit_code == 0, resultat.output
    assert "dream play --game snake" in resultat.output
    assert "--force" in CliRunner().invoke(app, commun).output  # déjà installé : pas d'écrasement silencieux
    assert CliRunner().invoke(app, [*commun, "--force"]).exit_code == 0


def test_export_sans_world_model(tmp_path):
    resultat = CliRunner().invoke(app, ["export", "--game", "snake", "--runs-dir", str(tmp_path)])
    assert resultat.exit_code != 0 and "dream train" in resultat.output


def test_poids_identiques_apres_aller_retour(petit_run, archive, tmp_path):
    runs, _ = petit_run
    telecharger(archive["archive"].as_uri(), archive["sha256"], tmp_path / "snake")
    a = DreamEnv.from_run(runs / "snake", CPU).denoiser.state_dict()
    b = DreamEnv.from_run(tmp_path / "snake", CPU).denoiser.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert np.isfinite(sum(float(v.float().sum()) for v in b.values()))
