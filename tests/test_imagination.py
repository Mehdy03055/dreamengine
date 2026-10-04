import numpy as np
import torch

from dreamengine.agent.actor_critic import ActorCritic
from dreamengine.agent.imagination import Contextes, imaginer, masque_avant_fin
from dreamengine.data.dataset import build_cache
from dreamengine.data.storage import EpisodeIndex
from dreamengine.world_model.diffusion import to_unit
from dreamengine.world_model.dream import DreamEnv

CPU = torch.device("cpu")


def agent():
    torch.manual_seed(0)
    return ActorCritic(5, channels=[8, 8, 8, 8], lstm=32)


class ReveFactice:
    """Rêve scripté : renvoie des images aléatoires et les fins de partie demandées."""

    def __init__(self, fins):
        self.fins, self.t, self.device, self.actifs = torch.tensor(fins), 0, CPU, []

    def reset(self, frames, actions):
        self.t = 0
        self.ctx = to_unit(torch.from_numpy(frames).permute(0, 1, 4, 2, 3))

    def step(self, a, actifs=None):
        self.actifs.append(actifs.tolist())
        b = len(a)
        image = torch.randint(0, 256, (b, 64, 64, 3), dtype=torch.uint8)
        fin = self.fins[:, self.t]
        self.t += 1
        return image, fin.long(), fin


def depart(b):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (b, 4, 64, 64, 3), dtype=np.uint8), rng.integers(0, 5, (b, 3))


def test_masque_apres_une_fin():
    fins = torch.tensor([[0, 0, 1, 0, 1], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    attendu = [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]]
    assert masque_avant_fin(fins).int().tolist() == attendu


def test_trajectoires_scriptees():
    fins = [[0, 0, 1, 0], [0, 0, 0, 0]]
    reve = ReveFactice(fins)
    traj = imaginer(agent(), reve, *depart(2), horizon=4)
    assert reve.actifs == [[True, True], [True, True], [True, True], [False, True]]  # finie au pas 2
    assert traj.actions.shape == traj.log_probs.shape == traj.recompenses.shape == (2, 4)
    assert traj.valeurs.shape == (2, 5)
    assert traj.masque.int().tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert traj.log_probs.requires_grad and traj.valeurs.requires_grad
    assert torch.allclose(traj.log_probs, torch.full((2, 4), -np.log(5.0)))  # politique uniforme au départ


def test_quinze_pas_dans_un_vrai_reve(petit_run):
    runs, _ = petit_run
    env = DreamEnv.from_run(runs / "snake", CPU)
    contextes = Contextes(build_cache(EpisodeIndex.load(runs / "snake" / "data", "snake")), seed=0)
    frames, actions, _ = contextes.tirer(3, step=0)
    traj = imaginer(agent(), env, frames, actions, horizon=15)
    assert traj.actions.shape == (3, 15) and traj.valeurs.shape == (3, 16)
    assert set(traj.recompenses.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert torch.equal(traj.masque, masque_avant_fin(traj.fins))


def test_contextes_tires_des_donnees_d_entrainement_seulement(petit_run):
    runs, _ = petit_run
    cache = build_cache(EpisodeIndex.load(runs / "snake" / "data", "snake"))
    contextes = Contextes(cache, seed=0)
    est_val = np.load(cache / "episode_is_val.npy")
    assert est_val.any() and not est_val.all()
    frames, actions, idx = contextes.tirer(64, step=3)
    assert not est_val[contextes.data.sample_episode[idx]].any()
    item = contextes.data[int(idx[5])]
    assert np.array_equal(frames[5], item["obs"].permute(0, 2, 3, 1).numpy())
    assert np.array_equal(actions[5], item["actions"][:3].numpy())
    # Même pas, mêmes contextes : la reprise d'un entraînement retire exactement les mêmes départs.
    assert np.array_equal(contextes.tirer(64, step=3)[2], idx)
    assert not np.array_equal(contextes.tirer(64, step=4)[2], idx)


def test_rejouer_les_valeurs_d_une_trajectoire():
    from dreamengine.agent.imagination import rejouer_valeurs

    ac = agent()
    torch.nn.init.normal_(ac.critic.weight)
    traj = imaginer(ac, ReveFactice([[0, 0, 0], [0, 1, 0]]), *depart(2), horizon=3)
    assert traj.images.shape == (2, 4, 3, 64, 64) and traj.contexte.shape == (2, 3, 3, 64, 64)
    # Le même réseau, rejoué sur les images vues, redonne exactement les valeurs de la trajectoire.
    assert torch.allclose(rejouer_valeurs(ac, traj), traj.valeurs.detach(), atol=1e-5)
