import json

import pytest
import torch
from typer.testing import CliRunner

from dreamengine.agent.imagination import Trajectoires
from dreamengine.agent.train import agent_loss, lambda_returns, load_agent, train_agent
from dreamengine.cli import app
from dreamengine.config import AgentSection, load_config
from dreamengine.data.dataset import build_cache
from dreamengine.data.storage import EpisodeIndex
from dreamengine.world_model.diffusion import to_unit

CPU = torch.device("cpu")


def test_lambda_returns_calcul_a_la_main():
    recompenses = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    fins = torch.tensor([[False, False, True], [False, False, False]])
    valeurs = torch.tensor([[0.5, 0.2, 0.1, 9.0], [0.0, 0.0, 0.0, 2.0]])
    g = lambda_returns(recompenses, fins, valeurs, gamma=0.9, lam=0.5)
    # Ligne 0 : la partie finit au pas 2, la valeur 9 de la suite ne compte pas.
    # G2 = 0 ; G1 = 1 + 0,9 (0,5 x 0,1 + 0,5 x 0) = 1,045 ; G0 = 0,9 (0,5 x 0,2 + 0,5 x 1,045) = 0,56025.
    # Ligne 1 : G2 = 1 + 0,9 x 2 = 2,8 ; G1 = 0,9 (0 + 0,5 x 2,8) = 1,26 ; G0 = 0,9 (0 + 0,5 x 1,26) = 0,567.
    attendu = torch.tensor([[0.56025, 1.045, 0.0], [0.567, 1.26, 2.8]])
    assert torch.allclose(g, attendu)


def test_lambda_returns_cas_limites():
    r = torch.tensor([[1.0, 0.0, 1.0]])
    fins = torch.zeros(1, 3, dtype=torch.bool)
    v = torch.tensor([[0.3, 0.6, 0.9, 2.0]])
    # λ = 1 : somme des points actualisée, complétée par la dernière valeur.
    assert torch.allclose(lambda_returns(r, fins, v, 0.5, 1.0)[0, 0], torch.tensor(1 + 0.25 * 1 + 0.125 * 2))
    # λ = 0 : un seul pas, puis la valeur estimée.
    assert torch.allclose(lambda_returns(r, fins, v, 0.5, 0.0)[0], torch.tensor([1 + 0.5 * 0.6, 0.5 * 0.9, 2.0]))


def test_les_pas_apres_une_fin_ne_comptent_pas():
    b, h = 2, 3
    traj = Trajectoires(
        actions=torch.zeros(b, h, dtype=torch.long),
        log_probs=torch.zeros(b, h, requires_grad=True),
        entropie=torch.ones(b, h),
        valeurs=torch.zeros(b, h + 1, requires_grad=True),
        recompenses=torch.tensor([[1.0, 5.0, 5.0], [1.0, 0.0, 0.0]]),
        fins=torch.tensor([[True, False, False], [False, False, False]]),
        masque=torch.tensor([[True, False, False], [True, True, True]]),
    )
    _, stats = agent_loss(traj, AgentSection())
    assert stats["points_par_trajectoire"] == pytest.approx(1.0)  # les 5 après la fin sont ignorés
    assert stats["fins_par_trajectoire"] == pytest.approx(0.5)


class ReveUneToucheGagnante:
    """Rêve factice : la touche 2 rapporte toujours un point, les autres rien."""

    device = CPU

    def reset(self, frames, actions):
        self.ctx = to_unit(torch.from_numpy(frames).permute(0, 1, 4, 2, 3))

    def step(self, a, actifs=None):
        image = torch.full((len(a), 64, 64, 3), 40, dtype=torch.uint8)
        return image, (a == 2).long(), torch.zeros(len(a), dtype=torch.bool)


def config(runs_cfg, **agent):
    cfg = load_config(runs_cfg)
    return cfg.model_copy(update={"agent": cfg.agent.model_copy(update=agent)})


def cache_de(runs):
    return build_cache(EpisodeIndex.load(runs / "snake" / "data", "snake"))


def test_l_agent_apprend_la_touche_qui_rapporte(petit_run, tmp_path):
    runs, cfg_path = petit_run
    cfg = config(cfg_path, lr=3e-3, batch_size=16, horizon=4, entropy=0.0, log_every=1000)
    r = train_agent(cfg, 5, cache_de(runs), tmp_path, CPU, steps=60, log=lambda _: None, dream=ReveUneToucheGagnante())
    assert r == {"step": 60, "stopped": "objectif"}
    agent, step = load_agent(tmp_path / "agent" / "checkpoint.pt", CPU)
    assert step == 60
    obs = torch.full((1, 3, 64, 64), to_unit(torch.tensor(40)).item())
    probas = agent(obs, agent.initial_state(1, CPU))[0].softmax(-1)[0]
    assert probas[2] > 0.9, probas


def test_reprise_exacte_dans_un_vrai_reve(petit_run, tmp_path):
    runs, cfg_path = petit_run
    cfg = config(cfg_path, batch_size=2, horizon=3, ckpt_every=100, keep_every=2)
    cache = cache_de(runs)

    def entrainer(dossier, steps):
        return train_agent(cfg, 5, cache, tmp_path / dossier, CPU, steps=steps, log=lambda _: None, dream=None)

    for dossier in ("dun_trait", "en_deux_fois"):
        (tmp_path / dossier).mkdir()
        for etape in ("world_model", "reward_end"):
            (tmp_path / dossier / etape).symlink_to(runs / "snake" / etape)
    entrainer("dun_trait", 4)
    entrainer("en_deux_fois", 2)
    assert entrainer("en_deux_fois", 4)["step"] == 4
    a = torch.load(tmp_path / "dun_trait/agent/checkpoint.pt", weights_only=False)
    b = torch.load(tmp_path / "en_deux_fois/agent/checkpoint.pt", weights_only=False)
    for nom, poids in a["model"].items():
        assert torch.equal(poids, b["model"][nom]), nom
    gardes = sorted(p.name for p in (tmp_path / "dun_trait/agent/checkpoints").iterdir())
    assert gardes == ["agent_0000002.pt", "agent_0000004.pt"]
    assert entrainer("dun_trait", 4)["stopped"] == "deja_fait"
    train_agent(cfg, 5, cache, tmp_path / "dun_trait", CPU, steps=1, restart=True, log=lambda _: None)
    assert not list((tmp_path / "dun_trait/agent/checkpoints").iterdir())  # anciens checkpoints gardés effacés


def test_arret_sur_duree(petit_run, tmp_path):
    runs, cfg_path = petit_run
    cfg = config(cfg_path)
    r = train_agent(cfg, 5, cache_de(runs), tmp_path, CPU, steps=10, hours=0.0, log=lambda _: None,
                    dream=ReveUneToucheGagnante())  # fmt: skip
    assert r["stopped"] == "duree" and r["step"] == 0


def test_commande_agent(petit_run):
    runs, cfg_path = petit_run
    args = ["agent", "--game", "snake", "--config", str(cfg_path), "--runs-dir", str(runs), "--steps", "2"]
    result = CliRunner().invoke(app, [*args, "--device", "cpu"])
    assert result.exit_code == 0, result.output
    assert "Agent : 2 mises à jour (objectif)" in result.output
    assert (runs / "snake" / "agent" / "agent.json").exists()


def test_commande_agent_sans_world_model(tmp_path):
    result = CliRunner().invoke(app, ["agent", "--game", "snake", "--runs-dir", str(tmp_path)])
    assert result.exit_code != 0 and "dream train" in result.output


def test_aucun_tenseur_converti_en_numpy_pendant_l_apprentissage(petit_run, tmp_path, monkeypatch):
    """Sur le GPU, un tenseur converti en numpy fait planter : le chemin complet est vérifié sur le processeur."""
    runs, cfg_path = petit_run
    cfg = config(cfg_path, batch_size=2, horizon=3)
    for etape in ("world_model", "reward_end"):
        (tmp_path / etape).symlink_to(runs / "snake" / etape)
    cache = cache_de(runs)

    def interdit(*_, **__):
        raise TypeError("can't convert cuda:0 device type tensor to numpy")

    monkeypatch.setattr(torch.Tensor, "__array__", interdit)
    assert train_agent(cfg, 5, cache, tmp_path, CPU, steps=1, log=lambda _: None)["step"] == 1


def test_le_critique_de_reference_suit_lentement():
    from dreamengine.agent.actor_critic import ActorCritic
    from dreamengine.agent.train import _suivre

    torch.manual_seed(0)
    agent, reference = ActorCritic(5, [8, 8, 8, 8], 16), ActorCritic(5, [8, 8, 8, 8], 16)
    avant = [p.clone() for p in reference.parameters()]
    _suivre(reference, agent, garde=0.98)
    for pr, a, p in zip(reference.parameters(), avant, agent.parameters(), strict=True):
        assert torch.allclose(pr, 0.98 * a + 0.02 * p, atol=1e-6)


def test_la_suite_estimee_par_le_critique_de_reference():
    traj = Trajectoires(
        actions=torch.zeros(1, 2, dtype=torch.long),
        log_probs=torch.zeros(1, 2, requires_grad=True),
        entropie=torch.ones(1, 2),
        valeurs=torch.zeros(1, 3, requires_grad=True),
        recompenses=torch.zeros(1, 2),
        fins=torch.zeros(1, 2, dtype=torch.bool),
        masque=torch.ones(1, 2, dtype=torch.bool),
    )
    a = AgentSection(entropy=0.0)
    sans = agent_loss(traj, a)[1]["perte_critique"]
    avec = agent_loss(traj, a, valeurs_cible=torch.full((1, 3), 2.0))[1]["perte_critique"]
    assert sans == 0.0 and avec > 0  # la cible vient du critique de référence, pas du critique lui-même


def test_meilleur_agent_garde_selon_le_reve(petit_run, tmp_path):
    from dreamengine.agent.train import MEILLEUR

    runs, cfg_path = petit_run
    cfg = config(cfg_path, lr=3e-3, batch_size=8, horizon=3, entropy=0.0, best_window=5, log_every=1000)
    train_agent(cfg, 5, cache_de(runs), tmp_path, CPU, steps=30, log=lambda _: None, dream=ReveUneToucheGagnante())
    resume = json.loads((tmp_path / "agent" / "agent.json").read_text())
    assert 5 <= resume["meilleur"]["step"] <= 30
    _, step = load_agent(tmp_path / "agent" / MEILLEUR, CPU)
    assert step == resume["meilleur"]["step"]
    train_agent(cfg, 5, cache_de(runs), tmp_path, CPU, steps=1, restart=True, log=lambda _: None,
                dream=ReveUneToucheGagnante())  # fmt: skip
    assert not (tmp_path / "agent" / MEILLEUR).exists()  # 1 mise à jour < fenêtre de 5 : pas encore de meilleur
