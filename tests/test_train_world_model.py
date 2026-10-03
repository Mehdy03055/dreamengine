import pytest
import torch
from typer.testing import CliRunner

from dreamengine.cli import app
from dreamengine.config import config_path, load_config
from dreamengine.data.dataset import build_cache
from dreamengine.data.storage import EpisodeIndex
from dreamengine.world_model.train import load_denoiser, train_world_model

PETIT = {
    "channels": [8, 8],
    "depths": [1, 1],
    "cond": 16,
    "batch_size": 4,
    "num_workers": 0,
    "ckpt_every": 2,
    "eval_every": 3,
    "val_batches": 2,
    "rollout_steps": 4,
    "warmup_steps": 2,
}


@pytest.fixture(scope="module")
def donnees(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    args = ["record", "--game", "snake", "--runs-dir", str(runs), "--transitions", "1500", "--workers", "1"]
    assert CliRunner().invoke(app, args).exit_code == 0
    return runs, build_cache(EpisodeIndex.load(runs / "snake" / "data", "snake"))


def config():
    cfg = load_config(config_path("snake"))
    return cfg.model_copy(update={"world_model": cfg.world_model.model_copy(update=PETIT)})


def entrainer(cache, out, **kw):
    return train_world_model(config(), 5, cache, out, torch.device("cpu"), log=lambda _: None, **kw)


def test_entrainement_court_produit_checkpoint_logs_et_apercu(donnees, tmp_path):
    _, cache = donnees
    r = entrainer(cache, tmp_path, steps=6)
    assert r == {"step": 6, "stopped": "objectif"}
    assert (tmp_path / "checkpoint.pt").exists()
    assert list((tmp_path / "tensorboard").iterdir())
    assert list((tmp_path / "rollouts").glob("*.gif"))
    denoiser = load_denoiser(tmp_path / "checkpoint.pt", torch.device("cpu"))
    assert not denoiser.training


def test_reprise_exacte(donnees, tmp_path):
    _, cache = donnees
    entrainer(cache, tmp_path / "dun_trait", steps=6)
    entrainer(cache, tmp_path / "en_deux_fois", steps=3)
    r = entrainer(cache, tmp_path / "en_deux_fois", steps=6)
    assert r["step"] == 6
    a = torch.load(tmp_path / "dun_trait/checkpoint.pt", weights_only=False)
    b = torch.load(tmp_path / "en_deux_fois/checkpoint.pt", weights_only=False)
    for cle in ("model", "ema"):
        for nom, poids in a[cle].items():
            assert torch.equal(poids, b[cle][nom]), (cle, nom)


def test_deja_entraine_et_arret_sur_duree(donnees, tmp_path):
    _, cache = donnees
    entrainer(cache, tmp_path, steps=2)
    assert entrainer(cache, tmp_path, steps=2)["stopped"] == "deja_fait"
    assert entrainer(cache, tmp_path, steps=1000, hours=0.0)["stopped"] == "duree"


def test_commande_train(donnees, tmp_path):
    runs, _ = donnees
    cfg_path = tmp_path / "snake.yaml"
    cfg_path.write_text(
        "game: {name: snake}\nworld_model: {channels: [8, 8], depths: [1, 1], cond: 16, batch_size: 4, "
        "num_workers: 0, eval_every: 100, ckpt_every: 100}\n"
        "reward_end: {channels: [8, 8], depths: [1, 1], cond: 16, lstm: 32, batch_size: 4, num_workers: 0, "
        "seq_len: 6, val_segments: 10}\n"
        "drift: {rollouts: 2, horizon: 4, one_step: 8, sampler_steps: [1], sampler_event_steps: [1], "
        "sampler_events: 4}\n"
    )
    args = ["train", "--game", "snake", "--config", str(cfg_path), "--runs-dir", str(runs)]
    result = CliRunner().invoke(app, [*args, "--steps", "3", "--reward-steps", "2"])
    assert result.exit_code == 0, result.output
    assert "World model : pas 3" in result.output
    assert "Modèle récompense/fin : pas 2" in result.output
    assert (runs / "snake" / "reward_end" / "checkpoint.pt").exists()
    result = CliRunner().invoke(app, [*args, "--only", "n_importe_quoi"])
    assert result.exit_code != 0


def test_commande_train_sans_donnees(tmp_path):
    result = CliRunner().invoke(app, ["train", "--game", "snake", "--runs-dir", str(tmp_path)])
    assert result.exit_code != 0 and "dream record" in result.output
