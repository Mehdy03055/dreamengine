"""Contrat que tout jeu DreamEngine respecte (cahier des charges, §6.1).

Un jeu est un `gymnasium.Env` : `reset(seed)`, `step(action)` qui renvoie
(observation, récompense, terminated, truncated, info), une observation RGB 64x64 uint8,
des actions discrètes et un comportement déterministe à seed fixée.

Chaque jeu fournit en plus, dans son propre fichier, ce dont le reste du code a besoin
pour l'exploiter sans le connaître : ses paramètres (`Params`), le nom de ses actions,
ses touches pour le mode humain et sa politique heuristique. Ajouter un jeu revient donc à
écrire un fichier dans `dreamengine/games/` et une config dans `configs/`.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pydantic import Field

from dreamengine.config import StrictModel

SIZE = 64  # côté de l'image, en pixels


class GameParams(StrictModel):
    """Paramètres communs ; chaque jeu les étend avec les siens."""

    max_steps: int = Field(1000, gt=0, description="Au-delà, l'épisode est tronqué (truncated).")


class DreamGame(gym.Env):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"]}

    Params: ClassVar[type[GameParams]] = GameParams
    random_outcome_grid: ClassVar[tuple[int, int] | None] = None  # forme des issues de `random_outcome`
    # Le jeu tire au hasard quand un point est marqué (Snake : la nouvelle pomme). Rêve et vrai jeu
    # peuvent alors légitimement diverger, même avec les mêmes touches (D-025).
    random_on_reward: ClassVar[bool] = False
    action_names: ClassVar[tuple[str, ...]]
    keymap: ClassVar[dict[str, int]]  # nom de touche Pygame -> action, pour `dream human`

    def __init__(self, params: GameParams | dict[str, Any] | None = None) -> None:
        super().__init__()
        self.params = params if isinstance(params, GameParams) else self.Params.model_validate(params or {})
        self.render_mode = "rgb_array"
        self.observation_space = spaces.Box(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(len(self.action_names))
        self.steps = 0
        self.score = 0
        self._done = True

    # --- interface Gymnasium -----------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.steps = 0
        self.score = 0
        self._done = False
        self._reset_state()
        return self._render(), self._info()

    def step(self, action):
        if self._done:
            raise RuntimeError("l'épisode est terminé : appeler reset() avant step()")
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"action invalide : {action} (actions valides : 0 à {self.action_space.n - 1})")
        reward, terminated = self._step_state(action)
        self.steps += 1
        self.score += reward
        truncated = not terminated and self.steps >= self.params.max_steps
        self._done = terminated or truncated
        return self._render(), float(reward), terminated, truncated, self._info()

    def render(self) -> np.ndarray:
        return self._render()

    def _info(self) -> dict[str, Any]:
        return {"score": self.score, "steps": self.steps}

    # --- à implémenter par chaque jeu --------------------------------------------------------

    @abstractmethod
    def _reset_state(self) -> None:
        """Tire l'état initial avec `self.np_random`."""

    @abstractmethod
    def _step_state(self, action: int) -> tuple[int, bool]:
        """Applique une action ; renvoie (récompense dans {-1, 0, 1}, terminated)."""

    @abstractmethod
    def _render(self) -> np.ndarray:
        """Image RGB (64, 64, 3) uint8 de l'état courant."""

    @abstractmethod
    def heuristic_action(self) -> int:
        """Action de la politique scriptée, qui peut lire l'état interne du jeu."""

    @staticmethod
    def frame_is_valid(img: np.ndarray) -> bool | None:
        """Dit si une image (64, 64, 3) a la structure d'une vraie image du jeu, sans connaître son état.

        Sert à mesurer la cohérence du rêve sans référence (D-025). None : le jeu ne fournit pas ce test.
        """
        return None

    @staticmethod
    def random_outcome(img: np.ndarray) -> int | None:
        """Issue du tirage au hasard que fait le jeu, lue sur l'image (Snake : la case de la nouvelle pomme).

        Sert à vérifier que le rêve tire son hasard comme le vrai jeu. None : pas de hasard lisible.
        """
        return None
