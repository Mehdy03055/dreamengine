from collections import deque

import numpy as np

from dreamengine.games.registry import make
from dreamengine.games.snake import CELL, POMME, TETE

HAUT, BAS, GAUCHE, DROITE = 1, 2, 3, 4


def snake(body, direction, apple):
    """Snake dans un état choisi : body liste de cases (tête en premier)."""
    env = make("snake")
    env.reset(seed=0)
    env.body = deque(body)
    env._occupied = set(body)
    env.direction = direction
    env.apple = apple
    return env


def pixel(obs, cell, dr=1, dc=1):
    """Couleur d'un pixel de la case (par défaut (1, 1), qui n'est jamais un œil ni un coin de pomme)."""
    return tuple(obs[cell[0] * CELL + dr, cell[1] * CELL + dc])


def test_depart_serpent_de_trois_cases_au_centre():
    env = make("snake")
    env.reset(seed=0)
    assert len(env.body) == 3
    assert env.body[0] == (8, 8)
    assert env.apple not in env.body


def test_manger_fait_grandir_et_replace_la_pomme():
    env = snake([(5, 5), (5, 4), (5, 3)], (0, 1), apple=(5, 6))
    obs, reward, terminated, _, info = env.step(0)
    assert reward == 1 and not terminated
    assert list(env.body) == [(5, 6), (5, 5), (5, 4), (5, 3)]
    assert env.apple not in env.body
    assert info["score"] == 1
    assert pixel(obs, env.apple) == POMME


def test_avancer_sans_manger_garde_la_longueur():
    env = snake([(5, 5), (5, 4), (5, 3)], (0, 1), apple=(0, 0))
    _, reward, terminated, _, _ = env.step(0)
    assert reward == 0 and not terminated
    assert list(env.body) == [(5, 6), (5, 5), (5, 4)]


def test_mourir_contre_un_mur():
    env = snake([(0, 5), (1, 5), (2, 5)], (-1, 0), apple=(9, 9))
    _, reward, terminated, truncated, _ = env.step(HAUT)
    assert reward == -1 and terminated and not truncated


def test_mourir_contre_soi():
    # Tête en (5,5) allant à droite, corps qui fait une boucle au-dessus : tourner vers le haut tue.
    env = snake([(5, 5), (5, 4), (4, 4), (4, 5), (4, 6)], (0, 1), apple=(9, 9))
    _, reward, terminated, _, _ = env.step(HAUT)
    assert reward == -1 and terminated


def test_entrer_dans_la_case_que_libere_la_queue_est_permis():
    env = snake([(5, 5), (5, 6), (4, 6), (4, 5)], (0, -1), apple=(9, 9))
    _, reward, terminated, _, _ = env.step(HAUT)  # (4,5) est la queue, qui avance en même temps
    assert reward == 0 and not terminated
    assert env.body[0] == (4, 5)


def test_demi_tour_ignore():
    env = snake([(5, 5), (5, 4), (5, 3)], (0, 1), apple=(9, 9))
    _, reward, terminated, _, _ = env.step(GAUCHE)
    assert not terminated and reward == 0
    assert env.body[0] == (5, 6) and env.direction == (0, 1)


def test_rien_continue_tout_droit():
    env = snake([(5, 5), (6, 5), (7, 5)], (-1, 0), apple=(9, 9))
    env.step(0)
    assert env.body[0] == (4, 5)


def test_rendu_tete_pomme_et_degrade_du_corps():
    env = snake([(5, 5), (5, 4), (5, 3), (5, 2)], (0, 1), apple=(10, 10))
    obs = env.render()
    assert pixel(obs, (5, 5)) == TETE
    assert pixel(obs, (10, 10)) == POMME
    assert pixel(obs, (0, 0)) == (0, 0, 0)
    verts = [pixel(obs, (5, c))[1] for c in (4, 3, 2)]
    assert verts == sorted(verts, reverse=True)  # plus clair près de la tête


def test_victoire_quand_la_grille_est_pleine():
    cases = [(r, c if r % 2 == 0 else 15 - c) for r in range(16) for c in range(16)]
    env = snake(list(reversed(cases[:-1])), (0, -1), apple=cases[-1])  # il ne manque qu'une case
    assert env.body[0] == (15, 1)
    _, reward, terminated, _, _ = env.step(0)
    assert reward == 1 and terminated


def test_heuristique_va_a_la_pomme():
    env = snake([(5, 5), (5, 4), (5, 3)], (0, 1), apple=(2, 9))
    for _ in range(7):
        _, reward, terminated, _, _ = env.step(env.heuristic_action())
        if reward == 1:
            break
    assert reward == 1 and not terminated


def test_heuristique_contourne_le_corps():
    # La pomme est juste à gauche de la tête, derrière le corps : il faut faire le tour.
    env = snake([(5, 5), (5, 4), (5, 3)], (0, 1), apple=(5, 2))
    for _ in range(12):
        _, reward, terminated, _, _ = env.step(env.heuristic_action())
        assert not terminated
        if reward == 1:
            break
    assert reward == 1


def test_heuristique_sans_chemin_choisit_le_plus_d_espace():
    env = snake([(5, 5), (5, 4), (5, 3)], (0, 1), apple=None)
    assert env.heuristic_action() in (HAUT, BAS, DROITE)
    obs = env.render()
    assert np.count_nonzero(obs.reshape(-1, 3).sum(1)) == 3 * CELL * CELL - 2  # 2 coins du museau


def test_le_museau_pointe_dans_la_direction_du_mouvement():
    coins_coupes = {
        (0, 1): [(0, 3), (3, 3)],
        (-1, 0): [(0, 0), (0, 3)],
        (0, -1): [(0, 0), (3, 0)],
        (1, 0): [(3, 0), (3, 3)],
    }
    for direction, coins in coins_coupes.items():
        env = snake([(8, 8), (8 - direction[0], 8 - direction[1])], direction, apple=(0, 0))
        case = env.render()[32:36, 32:36]
        assert sorted(zip(*np.nonzero(case.sum(-1) == 0), strict=True)) == sorted(coins), direction


def test_pomme_arrondie():
    env = snake([(8, 8), (8, 7)], (0, 1), apple=(2, 2))
    obs = env.render()
    assert pixel(obs, (2, 2), 0, 0) == (0, 0, 0)  # coin
    assert pixel(obs, (2, 2), 0, 1) == POMME


def test_lecture_de_la_case_de_la_pomme():
    env = snake([(5, 5), (5, 4), (5, 3)], (0, 1), apple=(2, 9))
    assert env.random_outcome(env.render()) == 2 * 16 + 9
    env.apple = None
    assert env.random_outcome(env.render()) is None
