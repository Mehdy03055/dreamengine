import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from dreamengine.agent.actor_critic import ActorCritic
from dreamengine.cli import app as cli
from dreamengine.eval.compare import planche_demo
from dreamengine.games.registry import make
from dreamengine.play.server import CompareSession, create_app
from dreamengine.world_model.dream import DreamEnv

CPU = torch.device("cpu")
NOMS = ["rien", "haut", "bas", "gauche", "droite"]
TOUCHES = {"up": 1, "down": 2, "left": 3, "right": 4}


def image(data: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(data)))


@pytest.fixture(scope="module")
def reve(petit_run):
    runs, _ = petit_run
    return DreamEnv.from_run(runs / "snake", CPU)


def test_partie_cote_a_cote_au_clavier(reve):
    session = CompareSession(reve, lambda: make("snake"), 5, seed=0)
    client = TestClient(create_app(session, "snake", NOMS, TOUCHES, fps=7, page_html="compare.html"))
    assert "Vrai jeu" in client.get("/").text and client.get("/config").json()["agent"] is False
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "reset"})
        etat = ws.receive_json()
        reve0, vrai0 = image(ws.receive_bytes()), image(ws.receive_bytes())
        assert etat["pas"] == 0 and etat["synchro"] and np.array_equal(reve0, vrai0)  # même départ
        ws.send_json({"type": "step", "action": 4})
        etat = ws.receive_json()
        assert image(ws.receive_bytes()).shape == image(ws.receive_bytes()).shape == (64, 64, 3)
        assert etat["pas"] == 1 and {"score_reve", "score_vrai", "fin_reve", "fin_vrai"} <= set(etat)


def test_l_agent_joue_a_la_place_du_clavier(reve):
    torch.manual_seed(0)
    agent = ActorCritic(5, [8, 8, 8, 8], 16)
    session = CompareSession(reve, lambda: make("snake"), 5, agent=agent, greedy=True, seed=0)
    session.reset()
    session.step(99)  # la touche du clavier est ignorée : c'est l'agent qui choisit
    assert session.etat()["pas"] == 1


def test_planche_de_demo():
    planche = planche_demo(np.zeros((64, 64, 3), np.uint8), np.full((64, 64, 3), 255, np.uint8), 3, 2)
    assert planche.shape == (64 * 4 + 28, 2 * 64 * 4 + 8, 3)
    assert planche[28:, :256].max() == 0 and planche[28:, -256:].min() == 255


def test_commande_compare_en_gif(petit_run, tmp_path):
    runs, cfg = petit_run
    commun = ["--game", "snake", "--config", str(cfg), "--runs-dir", str(runs), "--device", "cpu"]
    assert CliRunner().invoke(cli, ["agent", *commun, "--steps", "1"]).exit_code == 0
    gif = tmp_path / "demo.gif"
    resultat = CliRunner().invoke(cli, ["compare", *commun, "--gif", str(gif), "--steps", "5", "--seed", "1"])
    assert resultat.exit_code == 0, resultat.output
    with Image.open(gif) as g:
        assert g.size == (2 * 64 * 4 + 8, 64 * 4 + 28) and g.n_frames >= 2
