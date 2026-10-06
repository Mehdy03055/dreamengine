import numpy as np
import torch

from dreamengine.agent.actor_critic import ActorCritic
from dreamengine.eval.compare import Comparaison, apparier, chercher_exploits, planche_clip
from dreamengine.games.base import SIZE, DreamGame

CPU = torch.device("cpu")


class JeuMinute(DreamGame):
    """Vrai jeu scripté : un point au pas 2, la partie finit (−1) au pas 5."""

    action_names = ("rien", "gauche", "droite")
    keymap = {}

    def _reset_state(self) -> None:
        self.t = 0

    def _step_state(self, action: int) -> tuple[int, bool]:
        self.t += 1
        if self.t == 5:
            return -1, True
        return (1 if self.t == 2 else 0), False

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

    def __init__(self, points: list[int]) -> None:
        self.points, self.touches = points, []

    def reset(self, frames, actions):
        self.t, self.n = 0, len(frames)

    def step(self, actions, actifs=None):
        self.t += 1
        self.touches.append(torch.as_tensor(actions).tolist())
        image = torch.full((self.n, SIZE, SIZE, 3), self.t, dtype=torch.uint8)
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
    assert np.array_equal(r, v)  # même première image
    pas = comp.step([1, 2])
    assert reve.touches == [[1, 2]] and pas.comparable.all()
    assert pas.vrai[0, 0, 1].tolist() == [255, 255, 255]


def test_exploits_detectes_au_bon_pas():
    # Le rêve accorde le vrai point du pas 2 avec un pas de retard (toléré), en invente un au pas 4,
    # et oublie la mort du pas 5.
    res = chercher_exploits(agent(), ReveScripte([3, 4]), JeuMinute, [7], max_steps=20, device=CPU, avant=2, apres=1)
    tx = res["totaux"]
    assert tx["points"] == {"vrais": 1, "reves": 2, "concordants": 1, "inventes": 1, "manques": 0}
    assert tx["fins"] == {"vrais": 1, "reves": 0, "concordants": 0, "inventes": 0, "manques": 1}
    assert [(c["nature"], c["pas"]) for c in res["clips"]] == [("point_invente", 4), ("mort_oubliee", 5)]
    clip = res["clips"][0]
    assert len(clip["images"]) == 4 and planche_clip(clip)[0].shape == (64, 130, 3)  # rêve | bande | vrai


def test_plus_de_comparaison_apres_un_hasard():
    # Le vrai jeu marque au pas 2 et tire alors au hasard : le point rêvé du pas 4 ne compte plus.
    res = chercher_exploits(agent(), ReveScripte([2, 4]), JeuMinuteHasard, [7], max_steps=20, device=CPU)
    tx = res["totaux"]
    assert tx["divergences"] == 1 and tx["pas_comparables"] == 2
    assert tx["points"]["concordants"] == 1 and tx["points"]["inventes"] == 0
