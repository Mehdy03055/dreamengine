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


class DiffusionSection(StrictModel):
    """Dénoiseur EDM et échantillonneur ; valeurs de départ de DIAMOND (D-029)."""

    sigma_data: float = Field(0.5, gt=0)
    sigma_offset_noise: float = Field(0.3, ge=0, description="Décalage de couleur aléatoire par canal (offset noise).")
    train_sigma_loc: float = -0.4
    train_sigma_scale: float = Field(1.2, gt=0)
    train_sigma_min: float = Field(2e-3, gt=0)
    train_sigma_max: float = Field(20.0, gt=0)
    ctx_noise_max: float = Field(0.5, ge=0, description="Bruit maximal ajouté au contexte à l'entraînement (D-027).")
    sampling_steps: int = Field(3, ge=1, description="Pas d'Euler par image générée.")
    churn: float = Field(0.0, ge=0, description="Hasard ajouté à chaque pas d'échantillonnage (γ d'EDM, D-033).")
    sigma_min: float = Field(2e-3, gt=0)
    sigma_max: float = Field(5.0, gt=0)
    rho: float = Field(7.0, gt=0)


class WorldModelSection(StrictModel):
    """Taille du U-Net et entraînement du world model (D-004, D-028, D-029)."""

    channels: list[int] = Field(default_factory=lambda: [64, 64, 64, 64])
    depths: list[int] = Field(default_factory=lambda: [2, 2, 2, 2])
    cond: int = Field(256, gt=0)
    batch_size: int = Field(64, gt=0)
    lr: float = Field(1e-4, gt=0)
    weight_decay: float = Field(1e-2, ge=0)
    warmup_steps: int = Field(100, ge=0)
    max_grad_norm: float = Field(1.0, gt=0)
    ema_decay: float = Field(0.999, ge=0, lt=1)
    steps: int = Field(100_000, gt=0, description="Pas d'entraînement visés (reprise possible).")
    ckpt_every: int = Field(1000, gt=0)
    eval_every: int = Field(2500, gt=0)
    val_batches: int = Field(20, gt=0)
    rollout_steps: int = Field(32, gt=0, description="Longueur des rollouts enregistrés pendant l'entraînement.")
    num_workers: int = Field(3, ge=0)
    compile: bool = Field(True, description="torch.compile sur CUDA (D-003).")
    seed: int = 0


class RewardEndSection(StrictModel):
    """Modèle récompense/fin : CNN + LSTM (§6.3), valeurs de départ de DIAMOND (D-029)."""

    channels: list[int] = Field(default_factory=lambda: [32, 32, 32, 32])
    depths: list[int] = Field(default_factory=lambda: [2, 2, 2, 2])
    cond: int = Field(128, gt=0)
    lstm: int = Field(512, gt=0)
    seq_len: int = Field(19, gt=0, description="Longueur des séquences : horizon d'imagination (15) + contexte (4).")
    rare_fraction: float = Field(0.5, ge=0, lt=1, description="Part visée de séquences avec un événement rare.")
    batch_size: int = Field(32, gt=0)
    lr: float = Field(1e-4, gt=0)
    weight_decay: float = Field(1e-2, ge=0)
    warmup_steps: int = Field(100, ge=0)
    max_grad_norm: float = Field(100.0, gt=0)
    steps: int = Field(20_000, gt=0)
    ckpt_every: int = Field(1000, gt=0)
    eval_every: int = Field(2500, gt=0)
    val_segments: int = Field(2000, gt=0, description="Séquences de validation pour mesurer le F1.")
    num_workers: int = Field(3, ge=0)
    seed: int = 0


class DriftSection(StrictModel):
    """Mesure de la dérive et de la cohérence du rêve (§6.4, D-025, D-027)."""

    ctx_noise_levels: list[float] = Field(default_factory=lambda: [0.0, 0.05, 0.15])
    rollouts: int = Field(50, gt=0)
    horizon: int = Field(200, gt=0)
    one_step: int = Field(512, gt=0, description="Transitions de validation pour l'erreur à 1 pas.")
    min_validity: float = Field(0.9, ge=0, le=1, description="Part minimale d'images valides au dernier pas.")
    max_palette_ratio: float = Field(2.0, gt=0, description="Écart à la palette au dernier pas / au pas 1.")
    palette_floor: float = Field(0.01, ge=0, description="Écart à la palette toléré quel que soit le pas 1.")
    sampler_steps: list[int] = Field(default_factory=lambda: [3, 5], description="Passes ordinaires comparées.")
    sampler_event_steps: list[int] = Field(
        default_factory=lambda: [10, 20, 40], description="Passes après un événement rare comparées (D-034)."
    )
    sampler_events: int = Field(256, gt=0, description="Transitions avec événement rare pour comparer les réglages.")
    min_base_validity: float = Field(0.99, ge=0, le=1, description="Validité visée hors événement (D-034).")
    min_event_validity: float = Field(0.99, ge=0, le=1, description="Validité visée après un événement (D-034).")
    min_fps: float = Field(20.0, gt=0, description="Images/s minimales en jeu (15 exigées + marge, D-026).")
    random_events: int = Field(1024, gt=0, description="Tirages comparés entre rêve et vrai jeu (D-035).")
    permutations: int = Field(2000, gt=0, description="Permutations du test d'égalité des distributions (D-035).")


class PlaySection(StrictModel):
    """`dream play` : jeu dans le navigateur (§6.5)."""

    fps: int = Field(15, gt=0, le=30, description="Cadence de jeu en pas/s (D-026 : 7 pour Snake).")
    port: int = Field(8000, gt=0, lt=65536)


class AgentSection(StrictModel):
    """Agent acteur-critique entraîné uniquement dans le rêve (§6.6), valeurs de départ de DIAMOND."""

    channels: list[int] = Field(default_factory=lambda: [32, 32, 64, 64], description="Encodeur, un niveau par /2.")
    lstm: int = Field(512, gt=0)
    batch_size: int = Field(32, gt=0, description="Trajectoires imaginées par mise à jour.")
    horizon: int = Field(15, gt=0, description="Pas imaginés par trajectoire (H, §6.6).")
    gamma: float = Field(0.985, gt=0, le=1)
    td_lambda: float = Field(0.95, ge=0, le=1, description="λ des λ-returns.")
    entropy: float = Field(1e-2, ge=0, description="Poids du bonus d'entropie (D-043).")
    lr: float = Field(1e-4, gt=0)
    weight_decay: float = Field(0.0, ge=0)
    max_grad_norm: float = Field(10.0, gt=0, description="Écrêtage des gradients (D-045).")
    critic_ema: float = Field(
        0.98, ge=0, lt=1, description="Critique de référence : part gardée à chaque mise à jour (D-045 ; 0 : aucun)."
    )
    best_window: int = Field(500, gt=0, description="Mises à jour moyennées pour garder le meilleur agent (D-045).")
    steps: int = Field(25_000, gt=0, description="Mises à jour visées (D-038, reprise possible).")
    ckpt_every: int = Field(1000, gt=0)
    keep_every: int = Field(2500, gt=0, description="Checkpoints gardés pour la courbe d'apprentissage réelle.")
    log_every: int = Field(50, gt=0)
    compile: bool = Field(True, description="torch.compile du world model sur CUDA.")
    seed: int = 0


class EvalSection(StrictModel):
    """`dream eval` : l'agent dans le vrai jeu (§6.7)."""

    episodes: int = Field(100, gt=0, description="Parties par politique, à graines fixes.")
    seed: int = Field(1_000_000_000, ge=0, description="Première graine ; celles de la collecte sont sautées.")
    bootstrap: int = Field(10_000, gt=0, description="Rééchantillonnages du bootstrap (IC à 95 %).")
    curve_episodes: int = Field(20, gt=0, description="Parties par checkpoint gardé (courbe d'apprentissage).")
    dream_max_steps: int | None = Field(None, gt=0, description="Pas maximum d'une partie rêvée (défaut : du jeu).")
    gif_steps: int = Field(300, gt=0, description="Images du GIF d'une partie de l'agent.")
    exploit_clips: int = Field(10, ge=0, description="GIF d'exploits du rêve gardés (§6.7).")
    one_step_games: int = Field(20, ge=0, description="Vraies parties de l'agent prédites pas à pas par le rêve.")
    extreme_games: int = Field(3, ge=0, description="Parties rêvées les plus rémunératrices gardées en GIF.")
    memories: list[int] = Field(
        default_factory=lambda: [0, 16],
        description="Mémoires de l'agent comparées dans le rêve : 0 continue, k glissante de k images (D-044).",
    )


class WeightsSection(StrictModel):
    """Poids pré-entraînés publiés (D-046) : `dream download` les télécharge et vérifie leur empreinte."""

    url: str | None = Field(None, description="Adresse de l'archive (release GitHub).")
    sha256: str | None = Field(None, description="Empreinte SHA-256 attendue de l'archive.")


class Config(StrictModel):
    game: GameSection
    collect: CollectSection = Field(default_factory=CollectSection)
    data: DataSection = Field(default_factory=DataSection)
    human: HumanSection = Field(default_factory=HumanSection)
    diffusion: DiffusionSection = Field(default_factory=DiffusionSection)
    world_model: WorldModelSection = Field(default_factory=WorldModelSection)
    reward_end: RewardEndSection = Field(default_factory=RewardEndSection)
    drift: DriftSection = Field(default_factory=DriftSection)
    play: PlaySection = Field(default_factory=PlaySection)
    agent: AgentSection = Field(default_factory=AgentSection)
    eval: EvalSection = Field(default_factory=EvalSection)
    weights: WeightsSection = Field(default_factory=WeightsSection)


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
