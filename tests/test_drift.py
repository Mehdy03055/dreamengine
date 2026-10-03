import json

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from dreamengine.cli import app
from dreamengine.data.dataset import TransitionDataset, build_cache
from dreamengine.data.storage import EpisodeIndex
from dreamengine.eval.drift import PaletteError, palette_from_frames, premier_evenement, select_windows, ssim
from dreamengine.games.registry import make


def vraies_images(n=200, seed=0):
    env, rng, frames = make("snake"), np.random.default_rng(seed), []
    obs, _ = env.reset(seed=seed)
    while len(frames) < n:
        obs, _, t, tr, _ = env.step(env.heuristic_action() if rng.random() < 0.8 else int(rng.integers(5)))
        frames.append(obs)
        if t or tr:
            obs, _ = env.reset(seed=int(rng.integers(1000)))
    return np.stack(frames)


def test_ecart_a_la_palette():
    frames = vraies_images()
    pal = PaletteError(palette_from_frames(frames[:100]))
    assert pal(frames[100:]).max() < 0.005  # vraies images : écart quasi nul
    bruit = np.clip(frames[100:].astype(int) + np.random.default_rng(0).normal(0, 40, frames[100:].shape), 0, 255)
    assert pal(bruit.astype(np.uint8)).mean() > 0.03
    assert pal(frames[:3]).shape == (3,)


def test_ssim():
    frames = vraies_images(20)
    assert ssim(frames, frames) == pytest.approx(np.ones(20), abs=1e-4)
    bruit = np.random.default_rng(0).integers(0, 256, frames.shape, dtype=np.uint8)
    assert (ssim(frames, bruit) < 0.2).all()


def test_premier_evenement():
    rewards = np.array([[0, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, -1]])
    assert premier_evenement(rewards).tolist() == [1, 3, 2]  # le contexte (3 premières transitions) est ignoré


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    args = ["record", "--game", "snake", "--runs-dir", str(runs), "--transitions", "3000", "--workers", "1"]
    assert CliRunner().invoke(app, args).exit_code == 0
    cfg = runs / "snake.yaml"
    cfg.write_text(
        "game: {name: snake}\n"
        "world_model: {channels: [8, 8], depths: [1, 1], cond: 16, batch_size: 4, num_workers: 0, "
        "eval_every: 100, ckpt_every: 100}\n"
        "reward_end: {channels: [8, 8], depths: [1, 1], cond: 16, lstm: 32, batch_size: 4, num_workers: 0, "
        "seq_len: 6, val_segments: 10}\n"
        "drift: {rollouts: 3, horizon: 8, one_step: 16, sampler_steps: [1, 2], sampler_event_steps: [2, 3], "
        "sampler_events: 8, min_fps: 0.1}\n"
    )
    return runs, cfg


def test_fenetres(run):
    runs, _ = run
    val = TransitionDataset(build_cache(EpisodeIndex.load(runs / "snake" / "data", "snake")), "val")
    w = select_windows(val, horizon=8, n=5)
    assert w["frames"].shape[1:] == (12, 64, 64, 3)
    assert w["actions"].shape[1] == w["rewards"].shape[1] == 11
    with pytest.raises(ValueError, match="horizon"):
        select_windows(val, horizon=100_000, n=1)


def test_commande_train_complete_avec_derive(run):
    runs, cfg = run
    args = ["train", "--game", "snake", "--config", str(cfg), "--runs-dir", str(runs), "--steps", "2"]
    result = CliRunner().invoke(app, [*args, "--reward-steps", "2"])
    assert result.exit_code == 0, result.output
    assert "Dérive :" in result.output
    wm = runs / "snake" / "world_model"
    for fichier in ("drift.md", "drift.png", "drift_planche.png", "drift_rollout.gif", "dream.json", "drift.json"):
        assert (wm / fichier).exists(), fichier
    synthese = json.loads((wm / "drift.json").read_text())
    assert synthese["ctx_noise"] in (0.0, 0.05, 0.15)
    assert [lg["steps"] for lg in synthese["echantillonneur"]["ordinaire"]] == [1, 2]
    assert [lg["steps"] for lg in synthese["echantillonneur"]["evenement"]] == [2, 3]
    assert json.loads((wm / "dream.json").read_text()).keys() == {"ctx_noise", "sampling_steps", "event_steps"}
    assert "Réglage de l'échantillonneur" in (wm / "drift.md").read_text()
    assert "hasard" in synthese  # None si le mini-modèle ne dessine pas de pomme lisible
    assert synthese["reference_vraies_images"]["valide"] == 1.0
    assert "F1" in (wm / "drift.md").read_text()
    # Le rêve relit le niveau de bruit retenu.
    from dreamengine.world_model.dream import DreamEnv

    env = DreamEnv.from_run(runs / "snake", torch.device("cpu"))
    assert (env.ctx_noise, env.sampling_steps, env.event_steps) == (
        synthese["ctx_noise"],
        synthese["sampling_steps"],
        synthese["event_steps"],
    )


def test_permutation_detecte_une_difference_de_distribution():
    from dreamengine.eval.drift import test_de_permutation

    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 16, 800), rng.integers(0, 16, 800)
    biaise = np.where(rng.random(800) < 0.5, 0, rng.integers(0, 16, 800))  # la moitié des tirages en zone 0
    assert test_de_permutation(a, b, 16, 300)[1] > 0.05
    ecart, p = test_de_permutation(a, biaise, 16, 300)
    assert p < 0.01 and ecart > 0.3
