"""Jeu minimal pour tester la suite de conformité indépendamment des vrais jeux."""

import numpy as np

from dreamengine.games.base import SIZE, DreamGame
from dreamengine.games.registry import register


@register("factice")
class JeuFactice(DreamGame):
    """Un point qui se déplace sur une ligne : +1 en touchant le bord droit, -1 et fin au bord gauche."""

    action_names = ("rien", "gauche", "droite")
    keymap = {"left": 1, "right": 2}

    def _reset_state(self) -> None:
        self.x = int(self.np_random.integers(8, SIZE - 8))

    def _step_state(self, action: int) -> tuple[int, bool]:
        self.x += {0: 0, 1: -2, 2: 2}[action]
        if self.x <= 0:
            self.x = 0
            return -1, True
        if self.x >= SIZE - 1:
            self.x = 32
            return 1, False
        return 0, False

    def _render(self) -> np.ndarray:
        img = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        img[30:34, self.x] = (255, 255, 255)
        return img

    def heuristic_action(self) -> int:
        return 2
