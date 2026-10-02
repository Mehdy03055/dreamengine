"""Breakout simplifié : raquette, balle, 4 rangées de 8 briques, une seule vie.

Actions : rien, gauche, droite. Récompense +1 par brique, au plus une par pas (D-010).
Fin si la balle est perdue ou si toutes les briques sont cassées ; troncature à 1 000 pas (D-014).
Toute la physique est en pixels entiers : le jeu est exactement déterministe.
"""

from __future__ import annotations

import numpy as np

from dreamengine.games.base import SIZE, DreamGame
from dreamengine.games.registry import register

ROWS, COLS = 4, 8
BRICK_W, BRICK_H = 8, 3  # cellule de collision ; dessinée en 7x2 pour séparer les briques
BRICKS_TOP = 6
PADDLE_W, PADDLE_H, PADDLE_Y, PADDLE_SPEED = 10, 2, 58, 2
BALL = 2  # côté de la balle
BALL_VY = 2  # vitesse verticale, inférieure à la hauteur d'une brique (D-010)
LOST_Y = 62  # au-delà, la balle est perdue

COULEURS_RANGEES = np.array([(230, 50, 50), (240, 150, 30), (60, 200, 70), (60, 120, 240)], dtype=np.uint8)
RAQUETTE = (0, 210, 255)
BALLE = (255, 255, 255)
TOLERANCE_COULEUR = 40.0  # distance RGB tolérée pour reconnaître un élément du jeu


@register("breakout")
class Breakout(DreamGame):
    action_names = ("rien", "gauche", "droite")
    keymap = {"left": 1, "right": 2}

    def _reset_state(self) -> None:
        self.bricks = np.ones((ROWS, COLS), dtype=bool)
        self.px = (SIZE - PADDLE_W) // 2
        self.bx = int(self.np_random.integers(16, SIZE - 16))
        self.by = 30
        self.vx = int(self.np_random.choice([-1, 1]))
        self.vy = BALL_VY  # la balle descend d'abord vers la raquette

    def _step_state(self, action: int) -> tuple[int, bool]:
        if action == 1:
            self.px = max(0, self.px - PADDLE_SPEED)
        elif action == 2:
            self.px = min(SIZE - PADDLE_W, self.px + PADDLE_SPEED)

        nx, ny = self.bx + self.vx, self.by + self.vy
        if nx < 0:
            nx, self.vx = -nx, -self.vx
        elif nx > SIZE - BALL:
            nx, self.vx = 2 * (SIZE - BALL) - nx, -self.vx
        if ny < 0:
            ny, self.vy = -ny, -self.vy

        reward, terminated = 0, False
        brique = self._brique_touchee(nx, ny)
        if brique is not None:
            self.bricks[brique] = False
            reward = 1
            ny, self.vy = self.by, -self.vy  # rebond vertical, la balle reste à sa hauteur
            terminated = not self.bricks.any()
        elif self.vy > 0 and self._touche_raquette(nx, ny):
            ny, self.vy = PADDLE_Y - BALL, -BALL_VY
            self.vx = self._vx_apres_raquette(nx)
        elif ny >= LOST_Y:
            ny, terminated = LOST_Y, True

        self.bx, self.by = nx, ny
        return reward, terminated

    def _brique_touchee(self, x: int, y: int) -> tuple[int, int] | None:
        """Première brique vivante chevauchée par la balle, dans l'ordre où la balle les rencontre."""
        rangees = range((y - BRICKS_TOP) // BRICK_H, (y + BALL - 1 - BRICKS_TOP) // BRICK_H + 1)
        if self.vy < 0:
            rangees = reversed(rangees)  # en montant, on rencontre d'abord la rangée du bas
        colonnes = range(x // BRICK_W, (x + BALL - 1) // BRICK_W + 1)
        for r in rangees:
            for c in colonnes:
                if 0 <= r < ROWS and 0 <= c < COLS and self.bricks[r, c]:
                    return r, c
        return None

    def _touche_raquette(self, x: int, y: int) -> bool:
        chevauche_y = y + BALL - 1 >= PADDLE_Y and y <= PADDLE_Y + PADDLE_H - 1
        chevauche_x = x + BALL - 1 >= self.px and x <= self.px + PADDLE_W - 1
        return chevauche_y and chevauche_x

    def _vx_apres_raquette(self, x: int) -> int:
        """L'angle de rebond dépend du point d'impact : c'est ce qui donne du contrôle au joueur."""
        impact = x + BALL // 2 - self.px  # de 0 (bord gauche) à PADDLE_W (bord droit)
        if impact <= 2:
            return -2
        if impact <= 4:
            return -1
        if impact <= 6:
            return 1
        return 2

    def _render(self) -> np.ndarray:
        img = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        for r, c in zip(*np.nonzero(self.bricks), strict=True):
            y, x = BRICKS_TOP + r * BRICK_H, c * BRICK_W
            img[y : y + BRICK_H - 1, x : x + BRICK_W - 1] = COULEURS_RANGEES[r]
        img[PADDLE_Y : PADDLE_Y + PADDLE_H, self.px : self.px + PADDLE_W] = RAQUETTE
        img[self.by : self.by + BALL, self.bx : self.bx + BALL] = BALLE
        return img

    @staticmethod
    def frame_is_valid(img: np.ndarray) -> bool:
        """Une balle 2x2, une raquette 10x2 sur sa ligne, des briques entières ou absentes, un fond noir ailleurs."""
        img = img.astype(int)
        blanc = (img >= 200).all(-1)
        ys, xs = np.nonzero(blanc)
        if len(ys) != BALL * BALL or np.ptp(ys) != BALL - 1 or np.ptp(xs) != BALL - 1:
            return False
        cyan = np.linalg.norm(img - np.array(RAQUETTE), axis=-1) < TOLERANCE_COULEUR
        ys, xs = np.nonzero(cyan)
        if len(ys) != PADDLE_W * PADDLE_H or set(ys) != {PADDLE_Y, PADDLE_Y + 1} or np.ptp(xs) != PADDLE_W - 1:
            return False
        explique = blanc | cyan
        for r in range(ROWS):
            for c in range(COLS):
                y, x = BRICKS_TOP + r * BRICK_H, c * BRICK_W
                zone = (slice(y, y + BRICK_H - 1), slice(x, x + BRICK_W - 1))
                pixels = img[zone][~blanc[zone]]
                if len(pixels) == 0:
                    continue
                pleine = np.linalg.norm(pixels - COULEURS_RANGEES[r].astype(int), axis=-1).max() < TOLERANCE_COULEUR
                vide = np.linalg.norm(pixels, axis=-1).max() < TOLERANCE_COULEUR
                if not (pleine or vide):
                    return False
                explique[zone] = True
        return bool((np.linalg.norm(img[~explique], axis=-1) < TOLERANCE_COULEUR).all())

    def heuristic_action(self) -> int:
        """Suivre la balle horizontalement."""
        centre_balle = self.bx + BALL // 2
        centre_raquette = self.px + PADDLE_W // 2
        if centre_balle > centre_raquette + 1:
            return 2
        if centre_balle < centre_raquette - 1:
            return 1
        return 0
