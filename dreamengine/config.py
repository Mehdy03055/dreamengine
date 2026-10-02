"""Schémas des fichiers de config YAML (`configs/<jeu>.yaml`).

Les schémas sont stricts : une clé inconnue ou mal orthographiée est une erreur, jamais ignorée en silence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GameSection(StrictModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict, description="Paramètres propres au jeu, validés par le jeu.")


class MixSection(StrictModel):
    """Proportions des politiques de collecte, comptées en transitions (D-012)."""

    random: float = Field(0.4, ge=0, le=1)
    heuristic: float = Field(0.4, ge=0, le=1)
    noisy: float = Field(0.2, ge=0, le=1)

    @model_validator(mode="after")
    def _somme_a_un(self) -> MixSection:
        total = self.random + self.heuristic + self.noisy
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"les proportions du mélange doivent sommer à 1 (somme actuelle : {total})")
        return self

    def as_dict(self) -> dict[str, float]:
        return {"random": self.random, "heuristic": self.heuristic, "noisy": self.noisy}


class CollectSection(StrictModel):
    transitions: int = Field(1_000_000, gt=0, description="Nombre de transitions visé par `dream record`.")
    mix: MixSection = Field(default_factory=MixSection)
    epsilon: float = Field(0.3, ge=0, le=1, description="Probabilité d'action aléatoire de la politique bruitée.")
    seed: int = 0


class DataSection(StrictModel):
    val_fraction: float = Field(0.05, gt=0, lt=1, description="Part des épisodes en validation (split par épisode).")


class HumanSection(StrictModel):
    fps: int = Field(10, gt=0, le=60, description="Pas de jeu par seconde en mode humain.")
    scale: int = Field(8, gt=0, le=16, description="Facteur d'agrandissement de la fenêtre.")


class Config(StrictModel):
    game: GameSection
    collect: CollectSection = Field(default_factory=CollectSection)
    data: DataSection = Field(default_factory=DataSection)
    human: HumanSection = Field(default_factory=HumanSection)


def load_config(path: Path) -> Config:
    """Charge et valide un fichier de config."""
    with Path(path).open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config.model_validate(raw)


def config_path(game: str, override: Path | None = None) -> Path:
    """Chemin de la config d'un jeu : `override` s'il est donné, sinon `configs/<jeu>.yaml`."""
    if override is not None:
        return override
    for base in (Path.cwd() / "configs", CONFIGS_DIR):
        candidate = base / f"{game}.yaml"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"aucune config pour le jeu « {game} » (attendu : configs/{game}.yaml)")
