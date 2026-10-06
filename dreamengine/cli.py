"""Commande `dream` : point d'entrée unique de DreamEngine."""

from __future__ import annotations

import os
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
def record(
    game: str = GameOption,
    config: Path | None = ConfigOption,
    runs_dir: Path = RunsOption,
    transitions: int | None = typer.Option(None, min=1, help="Transitions à collecter (défaut : valeur de la config)."),
    workers: int = typer.Option(
        max(1, (os.cpu_count() or 2) - 1), min=1, help="Processus en parallèle (défaut : nombre de cœurs moins un)."
    ),
) -> None:
    """Collecter des épisodes (images, actions, récompenses, fins) avec les politiques de collecte.

    Mélange aléatoire / heuristique / heuristique bruitée compté en transitions. Les épisodes
    s'ajoutent à ceux déjà présents dans runs/<jeu>/data/ : relancer la commande complète la collecte.
    """
    from rich.console import Console
    from rich.table import Table

    from dreamengine.data.dataset import event_stats
    from dreamengine.data.record import record as collecter
    from dreamengine.data.storage import EpisodeIndex

    cfg, _ = _charger(game, config)
    r = collecter(cfg, runs_dir, transitions or cfg.collect.transitions, workers)
    idx = r["index"]

    console = Console()
    console.print(
        f"Session {r['session']} : {r['episodes']} épisodes, {r['transitions']:,} transitions "
        f"en {r['duree_s']:.0f} s ({r['debit']:,.0f} transitions/s, {r['taille_octets'] / 1e6:,.0f} Mo)"
    )
    table = Table(title=f"Données de {game} (toutes sessions) : {runs_dir / game / 'data'}")
    for col in ("politique", "épisodes", "transitions", "part", "score moyen"):
        table.add_column(col, justify="right")
    for politique, s in sorted(idx["par_politique"].items()):
        part = s["transitions"] / idx["transitions"]
        moyenne = s["score"] / s["episodes"]
        table.add_row(politique, f"{s['episodes']:,}", f"{s['transitions']:,}", f"{part:.1%}", f"{moyenne:.2f}")
    table.add_row("total", f"{idx['episodes']:,}", f"{idx['transitions']:,}", "", "", style="bold")
    console.print(table)
    console.print(
        f"Validation : {idx['val_episodes']:,} épisodes, {idx['val_transitions']:,} transitions. "
        f"Récompenses +1 : {idx['recompenses_pos']:,} ; -1 : {idx['recompenses_neg']:,}."
    )
    stats = event_stats(EpisodeIndex.load(runs_dir / game / "data", game))
    q = stats["score_cumule"]
    console.print(
        f"Événements rares : +1 sur {stats['recompense_pos']:.1%} des transitions, "
        f"-1 sur {stats['recompense_neg']:.1%}, fin de partie sur {stats['fins']:.1%}. "
        "Score accumulé au moment de la transition : "
        f"médiane {q['p50']:.0f}, 90 % sous {q['p90']:.0f}, 99 % sous {q['p99']:.0f}, max {q['max']}."
    )


@app.command()
def train(
    game: str = GameOption,
    config: Path | None = ConfigOption,
    runs_dir: Path = RunsOption,
    steps: int | None = typer.Option(None, min=1, help="Pas d'entraînement visés (défaut : valeur de la config)."),
    hours: float | None = typer.Option(None, min=0, help="Arrêter proprement après cette durée (en heures)."),
    restart: bool = typer.Option(False, help="Repartir de zéro au lieu de reprendre le dernier checkpoint."),
    device: str | None = typer.Option(None, help="cuda, mps ou cpu (défaut : le meilleur disponible)."),
    only: str | None = typer.Option(None, help="Une seule étape : world_model, reward_end ou drift."),
    reward_steps: int | None = typer.Option(None, min=1, help="Pas du modèle récompense/fin (défaut : config)."),
) -> None:
    """Entraîner le world model et le modèle récompense/fin, puis mesurer la dérive du rêve.

    Reprend automatiquement au dernier checkpoint : relancer la même commande continue l'entraînement.
    --steps et --hours s'appliquent au world model. Suivi en direct :
    tensorboard --logdir runs/<jeu>
    """
    from dreamengine.data.dataset import build_cache
    from dreamengine.data.storage import EpisodeIndex
    from dreamengine.device import pick_device
    from dreamengine.world_model.reward_end import train_reward_end
    from dreamengine.world_model.train import train_world_model

    if only not in (None, "world_model", "reward_end", "drift"):
        raise typer.BadParameter("valeurs possibles : world_model, reward_end, drift", param_hint="--only")

    cfg, env = _charger(game, config)
    data_dir = runs_dir / game / "data"
    index = EpisodeIndex.load(data_dir, game)
    if not index.episodes:
        raise typer.BadParameter(f"aucune donnée dans {data_dir} : lancer d'abord dream record --game {game}")
    typer.echo("Préparation du cache des données (une seule fois, quelques minutes)...")
    cache = build_cache(index)
    dev = pick_device(device)
    n_actions = env.action_space.n
    if only in (None, "world_model"):
        out = runs_dir / game / "world_model"
        r = train_world_model(cfg, n_actions, cache, out, dev, steps=steps, hours=hours, restart=restart)
        typer.echo(f"World model : pas {r['step']:,} ({r['stopped']}). Checkpoint : {out}")
        if r["stopped"] in ("duree", "interruption"):
            return  # le modèle récompense/fin attendra la fin du world model
    if only in (None, "reward_end"):
        out = runs_dir / game / "reward_end"
        r = train_reward_end(cfg, n_actions, cache, out, dev, steps=reward_steps, restart=restart)
        typer.echo(f"Modèle récompense/fin : pas {r['step']:,} ({r['stopped']}). Checkpoint : {out}")
        if r["stopped"] == "interruption":
            return
    if only in (None, "drift"):
        from dreamengine.eval.drift import evaluate_drift

        r = evaluate_drift(cfg, type(env), cache, runs_dir / game, dev, log=typer.echo)
        etat = "cohérent" if r["verdict"]["coherent"] else "pas encore cohérent"
        typer.echo(f"Dérive : {etat} sur {r['horizon']} pas. Rapport : {runs_dir / game / 'world_model' / 'drift.md'}")


@app.command()
def play(
    game: str = GameOption,
    config: Path | None = ConfigOption,
    runs_dir: Path = RunsOption,
    port: int | None = typer.Option(None, help="Port du serveur local (défaut : config, 8000)."),
    device: str | None = typer.Option(None, help="cuda, mps ou cpu (défaut : le meilleur disponible)."),
) -> None:
    """Jouer dans le navigateur : chaque image est générée par le world model, sans moteur de jeu.

    Il faut un world model : `dream download` (poids pré-entraînés, quelques minutes) ou `dream train`
    (une nuit). Ouvrir ensuite l'adresse affichée dans le navigateur (sous WSL, le navigateur Windows y
    accède directement). Ctrl-C pour arrêter.
    """
    import uvicorn

    from dreamengine.data.storage import EpisodeIndex
    from dreamengine.device import pick_device
    from dreamengine.games.registry import make
    from dreamengine.play.server import DreamSession, create_app, departs_donnees, departs_jeu
    from dreamengine.world_model.dream import DreamEnv

    cfg, env = _charger(game, config)
    if not (runs_dir / game / "world_model" / "checkpoint.pt").exists():
        raise typer.BadParameter(
            f"pas de world model dans {runs_dir / game} : lancer d'abord dream download --game {game} "
            f"(ou dream train --game {game})"
        )
    dream = DreamEnv.from_run(runs_dir / game, pick_device(device), compile=True)
    index = EpisodeIndex.load(runs_dir / game / "data", game)
    depart = departs_donnees(index) if index.episodes else departs_jeu(lambda: make(cfg.game.name, cfg.game.params))
    session = DreamSession(dream, depart, env.action_space.n)
    application = create_app(session, game, list(env.action_names), dict(env.keymap), cfg.play.fps)
    port = port or cfg.play.port
    typer.echo(f"Rêve de {game} prêt : ouvre http://localhost:{port} dans ton navigateur (Ctrl-C pour arrêter).")
    uvicorn.run(application, host="127.0.0.1", port=port, log_level="warning")


@app.command()
def agent(
    game: str = GameOption,
    config: Path | None = ConfigOption,
    runs_dir: Path = RunsOption,
    steps: int | None = typer.Option(None, min=1, help="Mises à jour visées (défaut : valeur de la config)."),
    hours: float | None = typer.Option(None, min=0, help="Arrêter proprement après cette durée (en heures)."),
    restart: bool = typer.Option(False, help="Repartir de zéro au lieu de reprendre le dernier checkpoint."),
    device: str | None = typer.Option(None, help="cuda, mps ou cpu (défaut : le meilleur disponible)."),
) -> None:
    """Entraîner un agent uniquement dans le rêve : le vrai jeu n'est jamais utilisé.

    Il faut d'abord `dream train`. L'agent part de vraies images tirées des données, puis joue de
    courtes parties dans le rêve. Reprend automatiquement au dernier checkpoint. Suivi en direct :
    tensorboard --logdir runs/<jeu>/agent
    """
    from dreamengine.agent.train import train_agent
    from dreamengine.data.dataset import build_cache
    from dreamengine.data.storage import EpisodeIndex
    from dreamengine.device import pick_device

    cfg, env = _charger(game, config)
    run = runs_dir / game
    for etape in ("world_model", "reward_end"):
        if not (run / etape / "checkpoint.pt").exists():
            raise typer.BadParameter(f"pas de {etape} dans {run} : lancer d'abord dream train --game {game}")
    cache = build_cache(EpisodeIndex.load(run / "data", game))
    dev = pick_device(device)
    r = train_agent(cfg, env.action_space.n, cache, run, dev, steps=steps, hours=hours, restart=restart, log=typer.echo)
    typer.echo(f"Agent : {r['step']:,} mises à jour ({r['stopped']}). Checkpoint : {run / 'agent'}")


@app.command(name="eval")
def evaluate(
    game: str = GameOption,
    config: Path | None = ConfigOption,
    runs_dir: Path = RunsOption,
    device: str | None = typer.Option(None, help="cuda, mps ou cpu (défaut : le meilleur disponible)."),
) -> None:
    """Évaluer l'agent du rêve dans le vrai jeu, face au hasard et à l'heuristique, et générer le rapport.

    100 parties à graines fixes par politique, intervalles de confiance à 95 % par bootstrap, score
    rêvé contre score réel, courbe d'apprentissage réelle. Il faut d'abord `dream agent`.
    """
    from rich.console import Console
    from rich.table import Table

    from dreamengine.device import pick_device
    from dreamengine.eval.real_env_eval import evaluate_agent

    cfg, _ = _charger(game, config)
    run = runs_dir / game
    if not (run / "agent" / "checkpoint.pt").exists():
        raise typer.BadParameter(f"pas d'agent dans {run} : lancer d'abord dream agent --game {game}")
    res = evaluate_agent(cfg, run, pick_device(device), log=typer.echo)

    table = Table(title=f"{game} : {res['politiques']['agent']['parties']} parties dans le vrai jeu")
    for col in ("politique", "moyenne", "écart-type", "IC 95 %"):
        table.add_column(col, justify="right")
    lignes = [*res["politiques"].items(), ("agent, touche préférée", res["agent_touche_preferee"])]
    lignes += [("agent dans le rêve", res["agent_dans_le_reve"])]
    lignes += [("touche préférée dans le rêve", res["agent_dans_le_reve_preferee"])]
    for nom, r in lignes:
        table.add_row(
            nom, f"{r['moyenne']:+.2f}", f"{r['ecart_type']:.2f}", f"[{r['ic_bas']:+.2f} ; {r['ic_haut']:+.2f}]"
        )
    Console().print(table)
    verdict = "oui" if res["verdict"]["ic_disjoints"] else "non"
    typer.echo(f"Critère : l'agent bat le hasard avec des intervalles disjoints : {verdict}.")
    retenue = "touche préférée" if res["politique_retenue"] == "preferee" else "tirage au sort"
    typer.echo(f"Politique retenue dans le rêve (D-048) : {retenue}.")
    from dreamengine.eval.report import write_report

    typer.echo(f"Rapport : {write_report(res, run)}")


@app.command()
def export(
    game: str = GameOption,
    config: Path | None = ConfigOption,
    runs_dir: Path = RunsOption,
    out: Path = typer.Option(Path("dist"), help="Dossier où écrire l'archive."),
) -> None:
    """Rassembler les poids entraînés d'un jeu dans une archive à publier (world model, récompense/fin, agent).

    Seuls les poids utiles pour jouer et évaluer sont gardés : ni optimiseur, ni données.
    """
    from dreamengine.export import exporter

    _charger(game, config)
    try:
        info = exporter(runs_dir / game, out / f"{game}.tar.gz")
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e), param_hint="--runs-dir") from None
    typer.echo(f"Archive : {info['archive']} ({info['octets'] / 1e6:.1f} Mo), fichiers : {', '.join(info['fichiers'])}")
    typer.echo(f"SHA-256 : {info['sha256']}")


@app.command()
def download(
    game: str = GameOption,
    config: Path | None = ConfigOption,
    runs_dir: Path = RunsOption,
    force: bool = typer.Option(False, help="Remplacer un world model déjà présent."),
) -> None:
    """Télécharger les poids pré-entraînés d'un jeu, pour jouer sans rien entraîner (quelques dizaines de Mo).

    L'empreinte SHA-256 du fichier est vérifiée avant de l'installer dans runs/<jeu>/.
    """
    from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn

    from dreamengine.export import deja_installe, telecharger

    cfg, _ = _charger(game, config)
    if not (cfg.weights.url and cfg.weights.sha256):
        raise typer.BadParameter(f"pas encore de poids publiés pour {game} (section weights de la config)")
    if deja_installe(runs_dir / game) and not force:
        raise typer.BadParameter(
            f"un world model existe déjà dans {runs_dir / game} : ajouter --force pour le remplacer"
        )
    with Progress(TextColumn("Téléchargement"), BarColumn(), DownloadColumn()) as barre:
        tache = barre.add_task("poids", total=None)

        def avancer(recu: int, total: int | None) -> None:
            barre.update(tache, completed=recu, total=total)

        try:
            noms = telecharger(cfg.weights.url, cfg.weights.sha256, runs_dir / game, avancer)
        except ValueError as e:
            raise typer.BadParameter(str(e)) from None
    typer.echo(f"Poids installés dans {runs_dir / game} : {', '.join(noms)}")
    typer.echo(f"Pour jouer : uv run dream play --game {game}")


@app.command()
def compare(
    game: str = GameOption,
    config: Path | None = ConfigOption,
    runs_dir: Path = RunsOption,
    agent: bool = typer.Option(False, "--agent", help="L'agent joue à ta place (il regarde le vrai jeu)."),
    gif: Path | None = typer.Option(None, help="Enregistrer une partie dans ce GIF, sans navigateur."),
    steps: int = typer.Option(300, min=1, help="Pas enregistrés dans le GIF."),
    seed: int | None = typer.Option(None, help="Graine de la première partie (aléatoire par défaut)."),
    port: int | None = typer.Option(None, help="Port du serveur local (défaut : config, 8000)."),
    device: str | None = typer.Option(None, help="cuda, mps ou cpu (défaut : le meilleur disponible)."),
) -> None:
    """Le rêve et le vrai jeu côte à côte, avec les mêmes touches : la démo principale du projet (§6.5).

    Les deux partent des mêmes 4 vraies images. Tu joues au clavier dans le navigateur, ou --agent fait
    jouer l'agent ; --gif enregistre une partie de l'agent dans un fichier, sans navigateur.
    """
    import json

    from dreamengine.device import pick_device
    from dreamengine.games.registry import make
    from dreamengine.play.server import CompareSession, create_app
    from dreamengine.world_model.dream import DreamEnv

    cfg, env = _charger(game, config)
    run = runs_dir / game
    if not (run / "world_model" / "checkpoint.pt").exists():
        raise typer.BadParameter(f"pas de world model dans {run} : lancer d'abord dream download --game {game}")
    dev = pick_device(device)
    acteur, memoire, greedy = None, 0, False
    if agent or gif is not None:
        from dreamengine.agent.train import MEILLEUR, load_agent

        chemin = run / "agent" / MEILLEUR
        if not chemin.exists():
            chemin = run / "agent" / "checkpoint.pt"
        if not chemin.exists():
            raise typer.BadParameter(f"pas d'agent dans {run} : lancer d'abord dream download ou dream agent")
        acteur, _ = load_agent(chemin, dev)
        resultats = run / "eval" / "eval.json"
        if resultats.exists():  # la politique et la mémoire retenues dans le rêve (D-044, D-048)
            r = json.loads(resultats.read_text())
            greedy = r.get("politique_retenue") == "preferee"
            memoire = r.get("memoire_preferee", 0) if greedy else r.get("memoire", 0)
    dream = DreamEnv.from_run(run, dev, compile=dev.type == "cuda" and gif is None)
    session = CompareSession(
        dream, lambda: make(cfg.game.name, cfg.game.params), env.action_space.n, acteur, memoire, greedy, seed
    )
    if gif is not None:
        from dreamengine.eval.compare import enregistrer_demo
        from dreamengine.human import save_gif

        images = enregistrer_demo(session, steps)
        save_gif(images, gif, fps=cfg.play.fps, scale=1)  # déjà agrandies, avec les scores
        etat = session.etat()
        typer.echo(
            f"GIF enregistré : {gif} ({len(images)} images ; score rêvé {etat['score_reve']}, "
            f"vrai {etat['score_vrai']})"
        )
        return
    import uvicorn

    application = create_app(
        session,
        game,
        list(env.action_names),
        dict(env.keymap),
        cfg.play.fps,
        page_html="compare.html",
        agent=acteur is not None,
    )
    port = port or cfg.play.port
    typer.echo(
        f"Rêve et vrai jeu de {game} prêts : ouvre http://localhost:{port} dans ton navigateur (Ctrl-C pour arrêter)."
    )
    uvicorn.run(application, host="127.0.0.1", port=port, log_level="warning")
