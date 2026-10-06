import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from dreamengine.cli import app as cli
from dreamengine.config import DiffusionSection
from dreamengine.data.storage import EpisodeIndex
from dreamengine.play.server import DreamSession, create_app, departs_donnees, departs_jeu
from dreamengine.world_model.diffusion import Denoiser
from dreamengine.world_model.dream import DreamEnv
from dreamengine.world_model.reward_end import RewardEndModel
from dreamengine.world_model.unet import DenoiserNet


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    args = ["record", "--game", "snake", "--runs-dir", str(runs), "--transitions", "800", "--workers", "1"]
    assert CliRunner().invoke(cli, args).exit_code == 0
    torch.manual_seed(0)
    denoiser = Denoiser(DenoiserNet(5, channels=[8, 8], depths=[1, 1], cond=16), DiffusionSection())
    env = DreamEnv(denoiser, RewardEndModel(5, [8, 8], [1, 1], 16, 32), torch.device("cpu"))
    session = DreamSession(
        env, departs_donnees(EpisodeIndex.load(runs / "snake" / "data", "snake")), n_actions=5, seed=0
    )
    keymap = {"up": 1, "down": 2, "left": 3, "right": 4}
    return TestClient(create_app(session, "snake", ["rien", "haut", "bas", "gauche", "droite"], keymap, fps=7))


def image(data: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(data)))


def test_page_et_config(client):
    assert "DreamEngine" in client.get("/").text
    cfg = client.get("/config").json()
    assert cfg["fps"] == 7 and cfg["touches"]["ArrowUp"] == 1 and cfg["jeu"] == "snake"


def test_partie_par_websocket(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "reset"})
        assert ws.receive_json()["pas"] == 0
        assert image(ws.receive_bytes()).shape == (64, 64, 3)
        for action in (1, 4, 0):
            ws.send_json({"type": "step", "action": action})
            etat = ws.receive_json()
            assert image(ws.receive_bytes()).shape == (64, 64, 3)
        assert etat["pas"] == 3 and etat["fps_generation"] > 0
        assert isinstance(etat["fin"], bool) and isinstance(etat["score"], int)


def test_messages_invalides(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "reset"})
        ws.receive_json(), ws.receive_bytes()
        ws.send_json({"type": "step", "action": 9})
        assert "action invalide" in ws.receive_json()["erreur"]
        ws.send_json({"type": "danse"})
        assert "inconnu" in ws.receive_json()["erreur"]


def test_commande_sans_modele(tmp_path):
    result = CliRunner().invoke(cli, ["play", "--game", "snake", "--runs-dir", str(tmp_path)])
    assert result.exit_code != 0 and "dream train" in result.output


def test_depart_sans_donnees_sur_la_premiere_image_d_une_vraie_partie():
    from dreamengine.games.registry import make

    depart = departs_jeu(lambda: make("snake"))
    images, touches = depart(np.random.default_rng(0))
    assert images.shape == (4, 64, 64, 3) and touches.tolist() == [0, 0, 0]
    assert all(np.array_equal(images[0], images[k]) for k in range(4))
    autre, _ = depart(np.random.default_rng(1))
    assert not np.array_equal(images[0], autre[0])  # une partie différente à chaque graine
