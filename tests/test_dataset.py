import pickle

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from dreamengine.data.dataset import TransitionDataset, build_cache, event_stats
from dreamengine.data.storage import Episode, EpisodeIndex, episode_entry, save_episode


def episode_marque(numero: int, longueur: int) -> Episode:
    """Épisode synthétique : l'image k vaut partout 10 * numero + k, l'action k vaut k % 5."""
    frames = np.stack([np.full((64, 64, 3), 10 * numero + k, dtype=np.uint8) for k in range(longueur + 1)])
    rewards = np.zeros(longueur, dtype=np.int8)
    rewards[1] = 1
    rewards[-1] = -1
    terminated = np.zeros(longueur, dtype=bool)
    terminated[-1] = True
    return Episode(frames, np.arange(longueur, dtype=np.uint8) % 5, rewards, terminated, np.zeros(longueur, bool))


def index_synthetique(tmp_path, longueurs=(6, 3, 8), val_fraction=0.0) -> EpisodeIndex:
    index = EpisodeIndex(tmp_path, "snake")
    entries = []
    for numero, n in enumerate(longueurs):
        ep_id = f"000-00-{numero:06d}"
        ep = episode_marque(numero, n)
        save_episode(tmp_path / f"episodes/{ep_id}.npz", ep)
        entries.append(episode_entry(ep_id, ep, "random", numero, val_fraction))
    index.add(entries)
    index.save()
    return index


def valeur(image: torch.Tensor) -> int:
    assert (image == image.flatten()[0]).all()
    return int(image.flatten()[0])


def test_formes_et_types(tmp_path):
    ds = TransitionDataset(build_cache(index_synthetique(tmp_path)), "train")
    assert len(ds) == 6 + 3 + 8
    s = ds[0]
    assert s["obs"].shape == (4, 3, 64, 64) and s["obs"].dtype == torch.uint8
    assert s["actions"].shape == (4,) and s["actions"].dtype == torch.int64
    assert s["next_obs"].shape == (3, 64, 64) and s["next_obs"].dtype == torch.uint8
    assert s["reward"].shape == () and s["terminated"].dtype == torch.bool


def test_alignement_image_action_recompense(tmp_path):
    ds = TransitionDataset(build_cache(index_synthetique(tmp_path)), "train")
    # Transition t = 5 du premier épisode : contexte = images 2..5, actions 2..5, cible = image 6.
    s = ds[5]
    assert [valeur(img) for img in s["obs"]] == [2, 3, 4, 5]
    assert s["actions"].tolist() == [2, 3, 4, 0]  # 5 % 5
    assert valeur(s["next_obs"]) == 6
    assert int(s["reward"]) == -1 and bool(s["terminated"])
    # Transition t = 1 : récompense +1, pas de fin.
    s = ds[1]
    assert int(s["reward"]) == 1 and not bool(s["terminated"])
    # Deuxième épisode (numéro 1), transition t = 2 : images 10..12, cible 13.
    s = ds[6 + 2]
    assert [valeur(img) for img in s["obs"]] == [10, 10, 11, 12]
    assert valeur(s["next_obs"]) == 13


def test_debut_d_episode_complete_par_la_premiere_image(tmp_path):
    ds = TransitionDataset(build_cache(index_synthetique(tmp_path)), "train")
    s = ds[0]
    assert [valeur(img) for img in s["obs"]] == [0, 0, 0, 0]
    assert s["actions"].tolist() == [0, 0, 0, 0]
    assert valeur(s["next_obs"]) == 1
    s = ds[1]
    assert [valeur(img) for img in s["obs"]] == [0, 0, 0, 1]
    assert s["actions"].tolist() == [0, 0, 0, 1]


def test_split_par_episode(tmp_path):
    index = index_synthetique(tmp_path, longueurs=(3,) * 20, val_fraction=0.3)
    cache = build_cache(index)
    train, val = TransitionDataset(cache, "train"), TransitionDataset(cache, "val")
    assert len(train) + len(val) == 60 and len(val) > 0
    episodes_val = {valeur(val[i]["obs"][0]) // 10 for i in range(len(val))}
    episodes_train = {valeur(train[i]["obs"][0]) // 10 for i in range(len(train))}
    assert not episodes_val & episodes_train


def test_cache_reutilise_puis_reconstruit_si_l_index_change(tmp_path):
    index = index_synthetique(tmp_path)
    cache = build_cache(index)
    date = (cache / "frames.npy").stat().st_mtime_ns
    assert build_cache(index) == cache
    assert (cache / "frames.npy").stat().st_mtime_ns == date
    ep = episode_marque(9, 4)
    save_episode(tmp_path / "episodes/001-00-000000.npz", ep)
    index.add([episode_entry("001-00-000000", ep, "random", 9, 0.0)])
    assert len(TransitionDataset(build_cache(index), "train")) == 17 + 4


def test_dataset_leger_a_envoyer_aux_processus(tmp_path):
    ds = TransitionDataset(build_cache(index_synthetique(tmp_path)), "train")
    ds[0]  # ouvre le memmap
    assert len(pickle.dumps(ds)) < 10_000


def test_dataloader(tmp_path):
    ds = TransitionDataset(build_cache(index_synthetique(tmp_path)), "train")
    batch = next(iter(DataLoader(ds, batch_size=8, shuffle=True)))
    assert batch["obs"].shape == (8, 4, 3, 64, 64)
    assert batch["reward"].shape == (8,)


def test_statistiques_des_evenements(tmp_path):
    stats = event_stats(index_synthetique(tmp_path))
    assert stats["transitions"] == 17
    assert stats["recompense_pos"] == pytest.approx(3 / 17)
    assert stats["recompense_neg"] == pytest.approx(3 / 17)
    assert stats["score_cumule"]["max"] == 1
