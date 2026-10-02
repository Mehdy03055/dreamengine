import numpy as np

from dreamengine.games.breakout import BALLE, LOST_Y, PADDLE_Y, RAQUETTE, ROWS
from dreamengine.games.registry import make

RIEN, GAUCHE, DROITE = 0, 1, 2


def breakout(bx, by, vx, vy, px=27, bricks=None):
    env = make("breakout")
    env.reset(seed=0)
    env.bx, env.by, env.vx, env.vy, env.px = bx, by, vx, vy, px
    if bricks is not None:
        env.bricks = bricks
    return env


def sans_briques():
    return np.zeros((4, 8), dtype=bool)


def test_depart():
    env = make("breakout")
    obs, _ = env.reset(seed=0)
    assert env.bricks.all() and env.bricks.shape == (ROWS, 8)
    assert env.vy > 0
    assert tuple(obs[env.by, env.bx]) == BALLE
    assert tuple(obs[PADDLE_Y, env.px]) == RAQUETTE


def test_raquette_bouge_et_reste_dans_l_ecran():
    env = breakout(30, 30, 1, 2, px=1)
    env.step(GAUCHE)
    assert env.px == 0
    env.step(GAUCHE)
    assert env.px == 0
    env.step(DROITE)
    assert env.px == 2


def test_rebond_sur_un_mur_lateral():
    env = breakout(1, 30, -2, 2)
    env.step(RIEN)
    assert (env.bx, env.vx) == (1, 2)
    env = breakout(61, 30, 2, 2)
    env.step(RIEN)
    assert (env.bx, env.vx) == (61, -2)


def test_rebond_au_plafond():
    env = breakout(30, 1, 1, -2, bricks=sans_briques())
    env.step(RIEN)
    assert (env.by, env.vy) == (1, 2)


def test_rebond_sur_la_raquette_selon_le_point_d_impact():
    for bx, vx_attendu in [(26, -2), (29, -1), (31, 1), (35, 2)]:
        env = breakout(bx - 0, PADDLE_Y - 3, 0, 2, px=27)
        _, reward, terminated, _, _ = env.step(RIEN)
        assert not terminated and reward == 0
        assert env.vy == -2 and env.by == PADDLE_Y - 2
        assert env.vx == vx_attendu, bx


def test_casse_d_une_brique():
    env = breakout(3, 19, 0, -2)  # sous la brique (rangée 3, colonne 0), en montant
    _, reward, terminated, _, info = env.step(RIEN)
    assert reward == 1 and not terminated
    assert not env.bricks[3, 0] and env.bricks.sum() == 31
    assert env.vy == 2 and env.by == 19
    assert info["score"] == 1


def test_au_plus_une_brique_par_pas():
    env = breakout(7, 19, 0, -2)  # la balle chevauche les colonnes 0 et 1
    _, reward, _, _, _ = env.step(RIEN)
    assert reward == 1
    assert env.bricks.sum() == 31


def test_perte_de_la_balle():
    env = breakout(5, LOST_Y - 2, 0, 2, px=40)
    _, reward, terminated, truncated, _ = env.step(RIEN)
    assert terminated and not truncated
    assert reward == 0  # Breakout ne pénalise pas la perte (cahier des charges, §6.1)


def test_victoire_quand_la_derniere_brique_tombe():
    bricks = sans_briques()
    bricks[3, 0] = True
    env = breakout(3, 19, 0, -2, bricks=bricks)
    _, reward, terminated, _, _ = env.step(RIEN)
    assert reward == 1 and terminated


def test_rendu_brique_cassee_disparait():
    env = breakout(3, 19, 0, -2)
    avant = env.render()
    env.step(RIEN)
    apres = env.render()
    assert avant[15, 0].any() and not apres[15, 0].any()


def test_heuristique_garde_la_balle_et_marque():
    env = make("breakout")
    env.reset(seed=0)
    terminated = truncated = False
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(env.heuristic_action())
    assert info["score"] >= 10
