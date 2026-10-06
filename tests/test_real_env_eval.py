import json

import numpy as np
import pytest
import torch

from dreamengine.agent.actor_critic import ActorCritic
from dreamengine.agent.train import train_agent
from dreamengine.config import load_config
from dreamengine.data.dataset import build_cache
from dreamengine.data.storage import EpisodeIndex
from dreamengine.eval.real_env_eval import (
    bootstrap_ic,
    evaluate_agent,
    graines_d_evaluation,
    jouer_agent,
    jouer_agent_dans_le_reve,
    jouer_politique,
    resume,
)
from dreamengine.games.registry import make
from dreamengine.world_model.dream import DreamEnv

CPU = torch.device("cpu")


def snake():
    return make("snake")


def agent():
    torch.manual_seed(0)
    ac = ActorCritic(5, channels=[8, 8, 8, 8], lstm=32)
    torch.nn.init.normal_(ac.actor.weight, std=0.5)  # une politique non uniforme, qui dépend de l'image
    return ac


def test_graines_distinctes_de_la_collecte():
    assert graines_d_evaluation(4, 10, {11, 13}) == [10, 12, 14, 15]


def test_bootstrap_deterministe_a_graine_fixee():
    scores = np.random.default_rng(0).normal(size=50)
    assert bootstrap_ic(scores, 1000, seed=3) == bootstrap_ic(scores, 1000, seed=3)
    assert bootstrap_ic(scores, 1000, seed=3) != bootstrap_ic(scores, 1000, seed=4)


def test_intervalles_corrects_sur_des_donnees_connues():
    assert bootstrap_ic(np.full(30, 2.0), 500) == (2.0, 2.0)
    scores = np.random.default_rng(1).normal(5.0, 2.0, size=400)
    bas, haut = bootstrap_ic(scores, 10_000)
    demi_largeur = 1.96 * scores.std(ddof=1) / np.sqrt(len(scores))  # théorie : ≈ 0,196
    assert bas < scores.mean() < haut
    assert (haut - bas) / 2 == pytest.approx(demi_largeur, rel=0.05)
    r = resume([1, 2, 3, 4], 100)
    assert r["moyenne"] == 2.5 and r["ecart_type"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))


def test_la_politique_aleatoire_retrouve_les_scores_de_la_semaine_1():
    graines = list(range(1000, 1060))
    scores, longueurs = jouer_politique(snake, "aleatoire", graines)
    assert -1.0 <= np.mean(scores) <= -0.6  # semaine 1 : -0,9 en moyenne
    assert (scores, longueurs) == jouer_politique(snake, "aleatoire", graines)
    heuristique, _ = jouer_politique(snake, "heuristique", graines[:10])
    assert np.mean(heuristique) > 5


def test_agent_reproductible_et_parties_independantes():
    graines = [5, 6, 7]
    scores, longueurs, images = jouer_agent(agent(), snake, graines, CPU, gif_steps=4)
    assert (scores, longueurs) == jouer_agent(agent(), snake, graines, CPU)[:2]
    # Chaque partie a son propre tirage : la jouer seule ou avec d'autres donne le même résultat.
    seul = jouer_agent(agent(), snake, [6], CPU)[:2]
    assert seul == ([scores[1]], [longueurs[1]])
    assert images.shape == (min(4, longueurs[0] + 1), 64, 64, 3)
    env = snake()
    assert np.array_equal(images[0], env.reset(seed=5)[0])


def test_touche_preferee_deterministe():
    a = jouer_agent(agent(), snake, [5, 6], CPU, greedy=True)[:2]
    assert a == jouer_agent(agent(), snake, [5, 6], CPU, greedy=True)[:2]


def test_agent_dans_le_reve(petit_run):
    runs, _ = petit_run
    dream = DreamEnv.from_run(runs / "snake", CPU)
    graines = [1, 2]
    from dreamengine.eval.compare import depart_commun

    departs = np.stack([depart_commun(snake(), g) for g in graines])
    scores, longueurs = jouer_agent_dans_le_reve(agent(), dream, departs, graines, max_steps=5)
    assert len(scores) == 2 and all(1 <= n <= 5 for n in longueurs)


@pytest.fixture(scope="module")
def run_evalue(petit_run, tmp_path_factory):
    runs, cfg_path = petit_run
    run = tmp_path_factory.mktemp("run") / "snake"
    run.mkdir()
    for dossier in ("data", "world_model", "reward_end"):
        (run / dossier).symlink_to(runs / "snake" / dossier)
    cfg = load_config(cfg_path)
    cfg = cfg.model_copy(
        update={
            "agent": cfg.agent.model_copy(update={"batch_size": 2, "horizon": 3, "keep_every": 1}),
            "eval": cfg.eval.model_copy(
                update={"episodes": 4, "bootstrap": 200, "curve_episodes": 2, "dream_max_steps": 5, "gif_steps": 10}
            ),
        }
    )
    cache = build_cache(EpisodeIndex.load(run / "data", "snake"))
    train_agent(cfg, 5, cache, run, CPU, steps=2, log=lambda _: None)
    return cfg, run, evaluate_agent(cfg, run, CPU, log=lambda _: None)


def test_evaluation_complete(run_evalue):
    _, run, res = run_evalue
    assert set(res["politiques"]) == {"aleatoire", "heuristique", "agent"}
    for r in (*res["politiques"].values(), res["agent_touche_preferee"], res["agent_dans_le_reve"]):
        assert r["parties"] == 4 and r["ic_bas"] <= r["moyenne"] <= r["ic_haut"]
    assert res["agent_dans_le_reve"]["longueur_moyenne"] <= 5
    assert [p["maj"] for p in res["courbe"]] == [1, 2]  # le dernier checkpoint est aussi le 2e gardé
    # Mémoire choisie sur le score dans le rêve (D-044), et le rêve retenu est celui de cette mémoire.
    reves = res["reve_par_memoire"]
    assert set(reves) == {"0", "16"}
    assert res["memoire"] == max((0, 16), key=lambda m: reves[str(m)]["moyenne"])
    assert res["agent_dans_le_reve"] == reves[str(res["memoire"])]
    assert res["gif_images"].shape[1:] == (64, 64, 3)
    sauve = json.loads((run / "eval" / "eval.json").read_text())
    assert sauve["verdict"].keys() == {"ic_disjoints", "bat_le_hasard", "ic_disjoints_preferee"}
    # Politique choisie dans le rêve (D-048) : 2 politiques x 2 mémoires comparées.
    assert {(r["politique"], r["memoire"]) for r in res["reves"]} == {
        (p, m) for p in ("tirage", "preferee") for m in (0, 16)
    }
    meilleure = max(res["reves"], key=lambda r: r["moyenne"])
    assert (
        res["politique_retenue"] == meilleure["politique"]
        or meilleure["moyenne"] == res["agent_dans_le_reve"]["moyenne"]
    )
    # Exploits du rêve (§6.7) et erreurs pas à pas sur les vraies parties de l'agent.
    tx = res["exploits"]["totaux"]
    assert tx["parties"] == 4 and tx["pas_comparables"] > 0
    for cle in ("points", "fins"):
        assert tx[cle]["concordants"] + tx[cle]["manques"] == tx[cle]["vrais"]
        assert tx[cle]["concordants"] + tx[cle]["inventes"] == tx[cle]["reves"]
    for clip in res["exploits"]["clips"]:
        assert (run / "eval" / clip["fichier"]).exists() and "images" not in clip
    assert len(res["reve_extremes"]) == 3  # les parties rêvées les plus rémunératrices, en GIF
    scores = [x["score"] for x in res["reve_extremes"]]
    assert scores == sorted(scores, reverse=True) and scores[0] == max(res["agent_dans_le_reve"]["scores"])
    assert all((run / "eval" / x["fichier"]).exists() and "images" not in x for x in res["reve_extremes"])
    assert res["un_pas"]["transitions"] > 0 and set(res["un_pas"]["points"]) >= {"fausses_alertes", "oublis"}
    assert "gif_images" not in sauve
    ecart = res["ecart_reve_reel"]
    attendu = np.mean(res["agent_dans_le_reve"]["scores"]) - np.mean(res["politiques"]["agent"]["scores"])
    assert ecart["moyenne"] == pytest.approx(attendu)


def test_phrases_de_l_ecart_reve_reel():
    from dreamengine.eval.report import _phrase_ecart

    assert "surestime" in _phrase_ecart({"ic_bas": 0.1, "ic_haut": 0.5})
    assert "sous-estime" in _phrase_ecart({"ic_bas": -0.5, "ic_haut": -0.1})
    assert "Aucun écart" in _phrase_ecart({"ic_bas": -0.1, "ic_haut": 0.1})


def test_graines_d_evaluation_jamais_vues_a_la_collecte(run_evalue):
    cfg, run, res = run_evalue
    collecte = {e["seed"] for e in EpisodeIndex.load(run / "data", "snake").episodes}
    graines = graines_d_evaluation(cfg.eval.episodes, cfg.eval.seed, collecte)
    assert res["graines"] == [graines[0], graines[-1]] and not set(graines) & collecte


def test_commande_eval(petit_run, run_evalue, tmp_path):
    from typer.testing import CliRunner

    from dreamengine.cli import app

    _, cfg_path = petit_run
    cfg, run, _ = run_evalue
    petite = tmp_path / "snake.yaml"
    petite.write_text(
        cfg_path.read_text()
        + "eval: {episodes: 3, bootstrap: 100, curve_episodes: 1, dream_max_steps: 3, gif_steps: 5}\n"
    )
    args = ["eval", "--game", "snake", "--config", str(petite), "--runs-dir", str(run.parent), "--device", "cpu"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "intervalles disjoints" in result.output and "agent dans le rêve" in result.output
    rapport = (run / "report.md").read_text()
    for morceau in ("Critère d'acceptation", "Mémoire et politique", "Exploits du rêve", "eval/courbe.png"):
        assert morceau in rapport
    for fichier in ("scores.png", "courbe.png", "agent.gif", "eval.json"):
        assert (run / "eval" / fichier).exists(), fichier


def test_commande_eval_sans_agent(tmp_path):
    from typer.testing import CliRunner

    from dreamengine.cli import app

    result = CliRunner().invoke(app, ["eval", "--game", "snake", "--runs-dir", str(tmp_path)])
    assert result.exit_code != 0 and "dream agent" in result.output


def test_evaluation_sans_tenseur_converti_en_numpy(petit_run, monkeypatch):
    """Sur le GPU, un tenseur converti en numpy fait planter : le chemin complet est vérifié sur le processeur."""
    runs, _ = petit_run
    dream = DreamEnv.from_run(runs / "snake", CPU)
    from dreamengine.eval.compare import depart_commun

    departs = np.stack([depart_commun(snake(), g) for g in (1, 2)])

    def interdit(*_, **__):
        raise TypeError("can't convert cuda:0 device type tensor to numpy")

    monkeypatch.setattr(torch.Tensor, "__array__", interdit)
    assert len(jouer_agent(agent(), snake, [1, 2], CPU, gif_steps=3)[0]) == 2
    assert len(jouer_agent(agent(), snake, [1, 2], CPU, greedy=True)[0]) == 2
    assert len(jouer_agent_dans_le_reve(agent(), dream, departs, [1, 2], max_steps=3)[0]) == 2
