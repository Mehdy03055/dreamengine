"""Commande `dream` : point d'entrée unique de DreamEngine."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(
    name="dream",
    help="DreamEngine : un jeu simulé par un réseau de neurones, et un agent qui apprend dans ce rêve.",
    no_args_is_help=True,
    add_completion=False,
)

GameOption = typer.Option(..., "--game", "-g", help="Nom du jeu (snake, breakout, ...).")
ConfigOption = typer.Option(None, "--config", "-c", help="Fichier YAML de config (défaut : configs/<jeu>.yaml).")
RunsOption = typer.Option(Path("runs"), "--runs-dir", help="Dossier des sorties (données, checkpoints, rapports).")


def _pas_encore(semaine: int) -> None:
    typer.echo(f"Cette commande sera disponible en semaine {semaine} (voir docs/PLAN.md).", err=True)
    raise typer.Exit(code=2)


def _charger(game: str, config: Path | None):
    from dreamengine.config import config_path, load_config
    from dreamengine.games.registry import make

    try:
        cfg = load_config(config_path(game, config))
        return cfg, make(cfg.game.name, cfg.game.params)
    except (FileNotFoundError, KeyError) as e:
        raise typer.BadParameter(str(e).strip("\"'"), param_hint="--game") from None


@app.command()
def human(
    game: str = GameOption,
    config: Path | None = ConfigOption,
    seed: int | None = typer.Option(None, help="Graine de la première partie (aléatoire par défaut)."),
    gif: Path | None = typer.Option(None, help="Enregistrer la session dans ce fichier GIF."),
) -> None:
    """Jouer au vrai jeu au clavier, pour vérifier qu'il est correct et jouable.

    Flèches pour jouer, R pour recommencer, Échap pour quitter.
    """
    from dreamengine.human import run_human

    cfg, env = _charger(game, config)
    scores = run_human(env, fps=cfg.human.fps, scale=cfg.human.scale, seed=seed, gif=gif)
    if scores:
        typer.echo(f"Parties terminées : {len(scores)} ; scores : {', '.join(map(str, scores))}")
    if gif is not None:
        typer.echo(f"GIF enregistré : {gif}")


@app.command()
def record(game: str = GameOption, config: Path | None = ConfigOption, runs_dir: Path = RunsOption) -> None:
    """Collecter des épisodes (images, actions, récompenses, fins) avec les politiques de collecte."""
    _pas_encore(1)


@app.command()
def train(game: str = GameOption) -> None:
    """Entraîner le world model de diffusion et le modèle récompense/fin de partie."""
    _pas_encore(2)


@app.command()
def play(game: str = GameOption) -> None:
    """Jouer dans le navigateur : chaque image est générée par le world model."""
    _pas_encore(2)


@app.command()
def agent(game: str = GameOption) -> None:
    """Entraîner un agent uniquement dans le rêve."""
    _pas_encore(3)


@app.command(name="eval")
def evaluate(game: str = GameOption) -> None:
    """Évaluer l'agent dans le vrai jeu et générer un rapport."""
    _pas_encore(3)


@app.command()
def compare(game: str = GameOption) -> None:
    """Afficher côte à côte le rêve et le vrai jeu recevant les mêmes actions."""
    _pas_encore(4)
