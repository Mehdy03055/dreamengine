"""Snake : grille 16x16 rendue en 64x64 (4 pixels par case).

Actions : rien, haut, bas, gauche, droite. « Rien » continue tout droit et un demi-tour
est ignoré (D-009). Récompense +1 par pomme, -1 à la mort (mur ou corps).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from dreamengine.games.base import SIZE, DreamGame
from dreamengine.games.registry import register

GRID = 16
CELL = SIZE // GRID

FOND = (0, 0, 0)
TETE = (250, 220, 40)
POMME = (230, 40, 40)
CORPS_CLAIR = np.array([60, 230, 80])  # juste derrière la tête
CORPS_SOMBRE = np.array([20, 110, 40])  # au bout de la queue
TOLERANCE_COULEUR = 40.0  # distance RGB au-delà de laquelle une case n'a pas de couleur franche

# Museau arrondi : coins avant de la tête laissés au fond, ici pour un serpent qui va vers la droite ;
# le masque est tourné pour les autres directions.
_MUSEAU_DROITE = np.zeros((CELL, CELL), dtype=bool)
_MUSEAU_DROITE[[0, CELL - 1], CELL - 1] = True
# Pomme arrondie : coins de la case laissés au fond.
_POMME = np.ones((CELL, CELL), dtype=bool)
_POMME[[0, 0, -1, -1], [0, -1, 0, -1]] = False

Cell = tuple[int, int]
DIRECTIONS: dict[int, Cell] = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
ACTION_DE: dict[Cell, int] = {d: a for a, d in DIRECTIONS.items()}
_QUARTS_DE_TOUR = {(0, 1): 0, (-1, 0): 1, (0, -1): 2, (1, 0): 3}  # rotation de _MUSEAU_DROITE par direction


def _dans_grille(cell: Cell) -> bool:
    return 0 <= cell[0] < GRID and 0 <= cell[1] < GRID


def _voisins(cell: Cell):
    for d in DIRECTIONS.values():
        yield (cell[0] + d[0], cell[1] + d[1]), d


@register("snake")
class Snake(DreamGame):
    action_names = ("rien", "haut", "bas", "gauche", "droite")
    keymap = {"up": 1, "down": 2, "left": 3, "right": 4}

    body: deque[Cell]
    direction: Cell
    apple: Cell | None

    def _reset_state(self) -> None:
        self.direction = DIRECTIONS[int(self.np_random.integers(1, 5))]
        centre = GRID // 2
        dr, dc = self.direction
        self.body = deque((centre - i * dr, centre - i * dc) for i in range(3))  # tête en premier
        self._occupied = set(self.body)
        self._placer_pomme()

    def _placer_pomme(self) -> bool:
        libres = [(r, c) for r in range(GRID) for c in range(GRID) if (r, c) not in self._occupied]
        if not libres:
            self.apple = None
            return False
        self.apple = libres[int(self.np_random.integers(len(libres)))]
        return True

    def _step_state(self, action: int) -> tuple[int, bool]:
        if action != 0:
            dr, dc = DIRECTIONS[action]
            if (dr, dc) != (-self.direction[0], -self.direction[1]):  # demi-tour ignoré
                self.direction = (dr, dc)
        tete = self.body[0]
        nouvelle = (tete[0] + self.direction[0], tete[1] + self.direction[1])
        if not _dans_grille(nouvelle):
            return -1, True

        mange = nouvelle == self.apple
        if not mange:  # la queue avance d'abord : on peut entrer dans la case qu'elle libère
            queue = self.body.pop()
            self._occupied.discard(queue)
        if nouvelle in self._occupied:
            if not mange:  # état figé à la mort
                self.body.append(queue)
                self._occupied.add(queue)
            return -1, True

        self.body.appendleft(nouvelle)
        self._occupied.add(nouvelle)
        if mange:
            grille_pleine = not self._placer_pomme()
            return 1, grille_pleine
        return 0, False

    def _render(self) -> np.ndarray:
        grille = np.zeros((GRID, GRID, 3), dtype=np.uint8)
        corps = np.array(self.body)
        # Dégradé de la tête vers la queue : l'ordre du corps se lit sur une seule image (D-019).
        t = np.linspace(0.0, 1.0, len(corps))[:, None]
        grille[corps[:, 0], corps[:, 1]] = ((1 - t) * CORPS_CLAIR + t * CORPS_SOMBRE).astype(np.uint8)
        grille[self.body[0]] = TETE
        img = np.repeat(np.repeat(grille, CELL, axis=0), CELL, axis=1)

        # Museau tourné vers la direction du mouvement : elle se lit sur une seule image (D-021).
        r, c = self.body[0]
        case = img[r * CELL : (r + 1) * CELL, c * CELL : (c + 1) * CELL]
        case[np.rot90(_MUSEAU_DROITE, _QUARTS_DE_TOUR[self.direction])] = FOND
        if self.apple is not None:
            r, c = self.apple
            img[r * CELL : (r + 1) * CELL, c * CELL : (c + 1) * CELL][_POMME] = POMME
        return img

    @staticmethod
    def _lire_cases(img: np.ndarray) -> np.ndarray | None:
        """Classe de chaque case (0 fond, 1 tête, 2 pomme, 3 corps), lue au centre ; None si une case est ambiguë."""
        centres = img.reshape(GRID, CELL, GRID, CELL, 3)[:, 1:3, :, 1:3].astype(float).mean(axis=(1, 3))
        segment = CORPS_CLAIR - CORPS_SOMBRE
        t = np.clip(((centres - CORPS_SOMBRE) @ segment) / (segment @ segment), 0, 1)
        distances = np.stack(
            [
                np.linalg.norm(centres - np.array(FOND), axis=-1),
                np.linalg.norm(centres - np.array(TETE), axis=-1),
                np.linalg.norm(centres - np.array(POMME), axis=-1),
                np.linalg.norm(centres - (CORPS_SOMBRE + t[..., None] * segment), axis=-1),
            ]
        )
        if (distances.min(axis=0) > TOLERANCE_COULEUR).any():
            return None
        return distances.argmin(axis=0)

    @staticmethod
    def frame_is_valid(img: np.ndarray) -> bool:
        """Chaque case a une couleur franche ; une tête, une pomme, un corps d'un seul tenant relié à la tête."""
        classe = Snake._lire_cases(img)
        if classe is None:
            return False
        tetes, pommes, corps = classe == 1, classe == 2, classe == 3
        if tetes.sum() != 1 or pommes.sum() != 1 or corps.sum() < 2:
            return False
        serpent = tetes | corps
        depart = tuple(int(v) for v in np.argwhere(tetes)[0])
        vus, pile = {depart}, [depart]
        while pile:
            for voisin, _ in _voisins(pile.pop()):
                if _dans_grille(voisin) and serpent[voisin] and voisin not in vus:
                    vus.add(voisin)
                    pile.append(voisin)
        return len(vus) == int(serpent.sum())

    random_outcome_grid = (GRID, GRID)
    random_on_reward = True  # la nouvelle pomme tombe au hasard

    @staticmethod
    def random_outcome(img: np.ndarray) -> int | None:
        """Case de la pomme (r * 16 + c) ; None si l'image n'a pas exactement une pomme lisible."""
        classe = Snake._lire_cases(img)
        if classe is None or (classe == 2).sum() != 1:
            return None
        r, c = np.argwhere(classe == 2)[0]
        return int(r) * GRID + int(c)

    def heuristic_action(self) -> int:
        """Plus court chemin (BFS) vers la pomme en évitant le corps ; sinon, le coup qui laisse le plus d'espace."""
        tete = self.body[0]
        obstacles = self._occupied - {self.body[-1]}  # la queue libère sa case au prochain pas
        premier_pas = self._bfs_vers_pomme(tete, obstacles)
        if premier_pas is not None:
            return ACTION_DE[premier_pas]

        meilleur, meilleure_place = 0, -1
        for cell, d in _voisins(tete):
            if _dans_grille(cell) and cell not in obstacles:
                place = self._espace_accessible(cell, obstacles)
                if place > meilleure_place:
                    meilleur, meilleure_place = ACTION_DE[d], place
        return meilleur

    def _bfs_vers_pomme(self, depart: Cell, obstacles: set[Cell]) -> Cell | None:
        if self.apple is None:
            return None
        premier: dict[Cell, Cell] = {}
        file = deque()
        for cell, d in _voisins(depart):
            if _dans_grille(cell) and cell not in obstacles:
                premier[cell] = d
                file.append(cell)
        while file:
            cell = file.popleft()
            if cell == self.apple:
                return premier[cell]
            for voisin, _ in _voisins(cell):
                if _dans_grille(voisin) and voisin not in obstacles and voisin not in premier:
                    premier[voisin] = premier[cell]
                    file.append(voisin)
        return None

    @staticmethod
    def _espace_accessible(depart: Cell, obstacles: set[Cell]) -> int:
        vus = {depart}
        pile = [depart]
        while pile:
            for voisin, _ in _voisins(pile.pop()):
                if _dans_grille(voisin) and voisin not in obstacles and voisin not in vus:
                    vus.add(voisin)
                    pile.append(voisin)
        return len(vus)
