import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from dreamengine.cli import app
from dreamengine.config import config_path, load_config
from dreamengine.data.dataset import SegmentDataset, build_cache
from dreamengine.data.storage import EpisodeIndex
from dreamengine.world_model.reward_end import (
    RewardEndModel,
    f1,
    load_reward_end,
    probabilites_de_tirage,
    train_reward_end,
)
from dreamengine.world_model.train import StepBatchSampler

PETIT = {"channels": [8, 8], "depths": [1, 1], "cond": 16, "lstm": 32, "batch_size": 4, "num_workers": 0}
PETIT |= {"ckpt_every": 2, "eval_every": 3, "val_segments": 20, "seq_len": 6}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    args = ["record", "--game", "snake", "--runs-dir", str(runs), "--transitions", "1500", "--workers", "1"]
    assert CliRunner().invoke(app, args).exit_code == 0
    return build_cache(EpisodeIndex.load(runs / "snake" / "data", "snake"))


def config():
    cfg = load_config(config_path("snake"))
    return cfg.model_copy(update={"reward_end": cfg.reward_end.model_copy(update=PETIT)})


def test_formes_et_memoire():
    model = RewardEndModel(5, [8, 8], [1, 1], 16, 32)
    obs, nxt = torch.rand(2, 7, 3, 64, 64), torch.rand(2, 7, 3, 64, 64)
    actions = torch.randint(0, 5, (2, 7))
    r, f, state = model(obs, actions, nxt)
    assert r.shape == (2, 7, 3) and f.shape == (2, 7, 2)
    # Dérouler pas à pas avec l'état du LSTM donne le même résultat que la séquence entière.
    state, sorties = None, []
    for t in range(7):
        rt, _, state = model(obs[:, t : t + 1], actions[:, t : t + 1], nxt[:, t : t + 1], state)
        sorties.append(rt)
    assert torch.allclose(torch.cat(sorties, 1), r, atol=1e-5)


def test_sequences(cache):
    ds = SegmentDataset(cache, "train", seq_len=6)
    s = ds[0]
    assert s["frames"].shape == (7, 3, 64, 64) and s["actions"].shape == (6,)
    # La dernière transition d'un épisode : une seule transition valide, le reste masqué.
    fin = int(np.flatnonzero(np.diff(ds.base.sample_episode))[0])
    s = ds[fin]
    assert s["mask"].tolist() == [True] + [False] * 5
    assert bool(s["terminated"][0]) or int(s["rewards"][0]) != 0 or ds.ep_len[ds.base.sample_episode[fin]] == 1000
    assert ds.has_event[fin] == (bool(s["terminated"][0]) or int(s["rewards"][0]) != 0)


def test_sur_echantillonnage(cache):
    ds = SegmentDataset(cache, "train", seq_len=6)
    probs = probabilites_de_tirage(ds.has_event, 0.5)
    lots = iter(StepBatchSampler(len(ds), 1000, seed=0, probs=probs))
    tires = np.concatenate([next(lots) for _ in range(5)])
    assert ds.has_event.mean() < 0.4
    assert ds.has_event[tires].mean() == pytest.approx(0.5, abs=0.03)


def test_f1():
    pred, cible = np.array([2, 2, 1, 0, 1]), np.array([2, 1, 1, 0, 2])
    assert f1(pred, cible, 2) == pytest.approx(0.5)
    assert f1(pred, cible, 0) == 1.0
    assert f1(np.ones(3), np.ones(3), 2) is None


def test_entrainement_court(cache, tmp_path):
    r = train_reward_end(config(), 5, cache, tmp_path, torch.device("cpu"), steps=4, log=lambda _: None)
    assert r["step"] == 4 and r["metriques"]["transitions"] > 0
    assert (tmp_path / "reward_end.json").exists()
    model = load_reward_end(tmp_path / "checkpoint.pt", torch.device("cpu"))
    assert not model.training
    assert (
        train_reward_end(config(), 5, cache, tmp_path, torch.device("cpu"), steps=4, log=lambda _: None)["stopped"]
        == "deja_fait"
    )
