import json

import numpy as np
import pytest

from dreamengine.data.collect import run_episode
from dreamengine.data.storage import EpisodeIndex, episode_entry, load_episode, save_episode, split_of
from dreamengine.games.registry import make


def episode(seed=0, policy="random"):
    return run_episode(make("snake"), policy, seed=seed, rng=np.random.default_rng(seed), epsilon=0.3)


def remplir(index: EpisodeIndex, session: int, n: int, val_fraction=0.05):
    entries = []
    for k in range(n):
        ep_id = f"{session:03d}-00-{k:06d}"
        ep = episode(seed=k)
        save_episode(index.data_dir / f"episodes/{ep_id}.npz", ep)
        entries.append(episode_entry(ep_id, ep, "random", k, val_fraction))
    index.add(entries)
    index.save()


def test_aller_retour_npz(tmp_path):
    ep = episode(seed=4, policy="heuristic")
    save_episode(tmp_path / "ep.npz", ep)
    lu = load_episode(tmp_path / "ep.npz")
    for champ in ("frames", "actions", "rewards", "terminated", "truncated"):
        assert np.array_equal(getattr(lu, champ), getattr(ep, champ))
        assert getattr(lu, champ).dtype == getattr(ep, champ).dtype


def test_compression_efficace(tmp_path):
    ep = episode(seed=4, policy="heuristic")
    save_episode(tmp_path / "ep.npz", ep)
    assert (tmp_path / "ep.npz").stat().st_size < ep.frames.nbytes / 20


def test_split_stable_et_proportionne():
    ids = [f"000-{w:02d}-{k:06d}" for w in range(4) for k in range(5000)]
    splits = [split_of(i, 0.05) for i in ids]
    assert splits == [split_of(i, 0.05) for i in ids]
    assert splits.count("val") / len(ids) == pytest.approx(0.05, abs=0.01)


def test_index_aller_retour_et_split_par_episode(tmp_path):
    index = EpisodeIndex(tmp_path, "snake")
    remplir(index, session=0, n=40, val_fraction=0.2)
    relu = EpisodeIndex.load(tmp_path, "snake")
    assert relu.episodes == index.episodes
    train = {e["id"] for e in relu.entries("train")}
    val = {e["id"] for e in relu.entries("val")}
    assert train and val and not train & val
    assert len(train) + len(val) == 40
    e = relu.entries()[0]
    assert np.array_equal(relu.load_episode(e).actions, episode(seed=0).actions)


def test_ajout_d_episodes_sans_casser_l_index(tmp_path):
    index = EpisodeIndex(tmp_path, "snake")
    remplir(index, session=index.next_session(), n=10)
    avant = {e["id"]: e["split"] for e in index.episodes}
    index = EpisodeIndex.load(tmp_path, "snake")
    assert index.next_session() == 1
    remplir(index, session=index.next_session(), n=10)
    index = EpisodeIndex.load(tmp_path, "snake")
    assert len(index.episodes) == 20
    assert all(e["split"] == avant[e["id"]] for e in index.episodes if e["id"] in avant)
    assert all((tmp_path / e["file"]).exists() for e in index.episodes)


def test_doublon_refuse(tmp_path):
    index = EpisodeIndex(tmp_path, "snake")
    remplir(index, session=0, n=2)
    with pytest.raises(ValueError, match="déjà présents"):
        remplir(index, session=0, n=1)


def test_mauvais_jeu_refuse(tmp_path):
    EpisodeIndex(tmp_path, "snake").save()
    with pytest.raises(ValueError, match="snake"):
        EpisodeIndex.load(tmp_path, "breakout")


def test_ecriture_atomique(tmp_path):
    index = EpisodeIndex(tmp_path, "snake")
    remplir(index, session=0, n=3)
    assert not list(tmp_path.glob("*.tmp"))
    assert json.loads((tmp_path / "index.json").read_text())["version"] == 1


def test_resume(tmp_path):
    index = EpisodeIndex(tmp_path, "snake")
    remplir(index, session=0, n=5)
    s = index.summary()
    assert s["episodes"] == 5
    assert s["transitions"] == sum(len(episode(seed=k)) for k in range(5))
    assert s["par_politique"]["random"]["episodes"] == 5
