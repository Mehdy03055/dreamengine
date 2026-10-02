"""Registre des jeux : nom -> classe.

Les modules de `dreamengine/games/` sont découverts automatiquement : un nouveau jeu
s'enregistre avec `@register("nom")` sans toucher à ce fichier ni au reste du code.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any

from dreamengine.games.base import DreamGame

_GAMES: dict[str, type[DreamGame]] = {}
_INTERNES = {"base", "registry"}
_decouverte_faite = False


def register(name: str):
    def decorator(cls: type[DreamGame]) -> type[DreamGame]:
        if name in _GAMES and _GAMES[name] is not cls:
            raise ValueError(f"un jeu nommé « {name} » est déjà enregistré")
        _GAMES[name] = cls
        cls.game_name = name
        return cls

    return decorator


def _decouvrir() -> None:
    global _decouverte_faite
    if _decouverte_faite:
        return
    import dreamengine.games as package

    for module in pkgutil.iter_modules(package.__path__):
        if module.name not in _INTERNES:
            importlib.import_module(f"{package.__name__}.{module.name}")
    _decouverte_faite = True


def game_names() -> list[str]:
    _decouvrir()
    return sorted(_GAMES)


def get_game_class(name: str) -> type[DreamGame]:
    _decouvrir()
    try:
        return _GAMES[name]
    except KeyError:
        raise KeyError(f"jeu inconnu : « {name} » (jeux disponibles : {', '.join(game_names())})") from None


def make(name: str, params: dict[str, Any] | None = None) -> DreamGame:
    """Crée un jeu ; ses paramètres sont validés par son schéma `Params` (clé inconnue rejetée)."""
    return get_game_class(name)(params)
