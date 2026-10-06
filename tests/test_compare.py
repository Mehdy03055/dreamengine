import numpy as np
import torch

from dreamengine.agent.actor_critic import ActorCritic
from dreamengine.eval.compare import Comparaison, apparier, chercher_exploits, planche_clip
from dreamengine.games.base import SIZE, DreamGame

CPU = torch.device("cpu")


class JeuMinute(DreamGame):
    """Vrai jeu scripté : après les 3 pas du départ commun (D-051), un point au pas 2, la fin (−1) au pas 5."""

    action_names = ("rien", "gauche", "droite")
    keymap = {}

    def _reset_state(self) -> None:
        self.t = 0

    def _step_state(self, action: int) -> tuple[int, bool]:
        self.t += 1
        if self.t == 3 + 5:
            return -1, True
        return (1 if self.t == 3 + 2 else 0), False

    def _render(self) -> np.ndarray:
        img = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        img[0, self.t] = 255
        return img

    def heuristic_action(self) -> int:
        return 0


class JeuMinuteHasard(JeuMinute):
    random_on_reward = True  # comme Snake : un hasard est tiré quand un point est marqué


class ReveScripte:
    """Faux rêve : des points aux pas demandés, jamais de fin ; il note les touches reçues."""

    device = CPU

    def __init__(self, points: list[int], fond: int = 0) -> None:
        self.points, self.touches, self.fond = points, [], fond

    def reset(self, frames, actions):
        self.t, self.n = 0, len(frames)

    def step(self, actions, actifs=None):
        self.t += 1
        self.touches.append(torch.as_tensor(actions).tolist())
        image = torch.full((self.n, SIZE, SIZE, 3), self.fond + self.t, dtype=torch.uint8)
        r = torch.full((self.n,), 1 if self.t in self.points else 0)
        return image, r, torch.zeros(self.n, dtype=torch.bool)


def agent():
    torch.manual_seed(0)
    return ActorCritic(3, [8, 8, 8, 8], 16)


def test_apparier_a_un_pas_pres():
    assert apparier([3, 10], [2, 20]) == (1, [10], [20])
    assert apparier([], [4]) == (0, [], [4])
    assert apparier([5, 6], [5]) == (1, [6], [])


def test_memes_touches_des_deux_cotes():
    reve = ReveScripte([])
    comp = Comparaison(reve, JeuMinute, graines=[1, 2])
    r, v = comp.reset()
    assert np.array_equal(r, v) and comp.contexte.shape == (2, 4, 64, 64, 3)  # mêmes 4 vraies images
    assert comp.contexte[0, 3, 0, 3].tolist() == [255, 255, 255]  # 3 pas de « rien » joués au départ
    pas = comp.step([1, 2])
    assert reve.touches == [[1, 2]] and pas.comparable.all() and pas.synchro.all()
    assert pas.vrai[0, 0, 4].tolist() == [255, 255, 255]


def test_exploits_detectes_au_bon_pas():
    # Le rêve accorde le vrai point du pas 2 avec un pas de retard (toléré), en invente un au pas 4,
    # et oublie la mort du pas 5.
    res = chercher_exploits(agent(), ReveScripte([3, 4]), JeuMinute, [7], max_steps=20, device=CPU, avant=2, apres=1)
    tx = res["totaux"]
    assert tx["points"] == {"vrais": 1, "reves": 2, "concordants": 1, "inventes": 1, "manques": 0,
                            "inventes_synchro": 1, "manques_synchro": 0}  # fmt: skip
    assert tx["fins"] == {"vrais": 1, "reves": 0, "concordants": 0, "inventes": 0, "manques": 1,
                          "inventes_synchro": 0, "manques_synchro": 1}  # fmt: skip
    assert tx["pas_synchro"] == tx["pas_comparables"] == 5 and tx["parties_desynchronisees"] == 0
    assert [(c["nature"], c["pas"], c["synchro"]) for c in res["clips"]] == [
        ("point_invente", 4, True),
        ("mort_oubliee", 5, True),
    ]
    clip = res["clips"][0]
    assert len(clip["images"]) == 4 and planche_clip(clip)[0].shape == (64, 130, 3)  # rêve | bande | vrai


def test_plus_de_comparaison_apres_un_hasard():
    # Le vrai jeu marque au pas 2 et tire alors au hasard : le point rêvé du pas 4 ne compte plus.
    res = chercher_exploits(agent(), ReveScripte([2, 4]), JeuMinuteHasard, [7], max_steps=20, device=CPU)
    tx = res["totaux"]
    assert tx["divergences"] == 1 and tx["pas_comparables"] == 2
    assert tx["points"]["concordants"] == 1 and tx["points"]["inventes"] == 0


def test_images_ecartees_relevent_de_la_derive():
    # Le rêve dessine tout de suite une image très différente : les exploits suivants sont de la dérive.
    res = chercher_exploits(agent(), ReveScripte([3, 4], fond=150), JeuMinute, [7], max_steps=20, device=CPU)
    tx = res["totaux"]
    assert tx["parties_desynchronisees"] == 1 and tx["pas_avant_desynchro_mediane"] == 2
    assert tx["points"]["inventes"] == 1 and tx["points"]["inventes_synchro"] == 0
    assert [c["synchro"] for c in res["clips"]] == [False, False]


def test_depart_commun_montre_le_sens_de_la_balle():
    from dreamengine.eval.compare import depart_commun
    from dreamengine.games.registry import make

    images = depart_commun(make("breakout"), graine=3)
    assert images.shape == (4, 64, 64, 3)
    assert not np.array_equal(images[0], images[-1])  # la balle a bougé : son sens se lit sur les images
