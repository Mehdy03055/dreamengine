"""`dream human` : jouer au vrai jeu au clavier dans une fenêtre Pygame."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

from dreamengine.games.base import SIZE, DreamGame

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

BANDEAU = 36  # hauteur du bandeau d'informations sous le jeu, en pixels
GIF_SCALE = 4


def _action_clavier(game: DreamGame, appui: int | None) -> int:
    """Dernière touche appuyée depuis le pas précédent, sinon touche maintenue, sinon « rien »."""
    if appui is not None:
        return appui
    enfoncees = pygame.key.get_pressed()
    for nom, action in game.keymap.items():
        if enfoncees[pygame.key.key_code(nom)]:
            return action
    return 0


def save_gif(frames: list[np.ndarray], path: Path, fps: int, scale: int = GIF_SCALE) -> None:
    images = [Image.fromarray(np.kron(f, np.ones((scale, scale, 1), dtype=np.uint8))) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0)


def run_human(
    game: DreamGame,
    fps: int,
    scale: int,
    seed: int | None = None,
    gif: Path | None = None,
    max_frames: int | None = None,
    pause_au_depart: bool = True,
) -> list[int]:
    """Boucle de jeu ; renvoie les scores des parties terminées.

    Avec `pause_au_depart`, chaque partie attend une première touche de jeu avant de démarrer.
    """
    pygame.init()
    largeur = SIZE * scale
    ecran = pygame.display.set_mode((largeur, largeur + BANDEAU))
    pygame.display.set_caption(f"DreamEngine : {game.game_name}")
    police = pygame.font.Font(None, 26)
    horloge = pygame.time.Clock()

    obs, info = game.reset(seed=seed)
    frames, scores = [obs], []
    termine, appui, n_frames = False, None, 0
    en_attente = pause_au_depart
    en_cours = True
    while en_cours:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                en_cours = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                obs, info = game.reset()
                frames.append(obs)
                termine, appui, en_attente = False, None, pause_au_depart
            elif event.type == pygame.KEYDOWN and pygame.key.name(event.key) in game.keymap:
                appui = game.keymap[pygame.key.name(event.key)]
                en_attente = False

        if not termine and not en_attente:
            obs, _, terminated, truncated, info = game.step(_action_clavier(game, appui))
            appui = None
            frames.append(obs)
            if terminated or truncated:
                termine = True
                scores.append(info["score"])

        image = pygame.surfarray.make_surface(obs.transpose(1, 0, 2))
        ecran.blit(pygame.transform.scale(image, (largeur, largeur)), (0, 0))
        ecran.fill((25, 25, 25), (0, largeur, largeur, BANDEAU))
        texte = f"score {info['score']}   pas {info['steps']}"
        if en_attente:
            texte = "appuie sur une flèche pour commencer"
        elif termine:
            texte += "   fin : R rejouer, Échap quitter"
        ecran.blit(police.render(texte, True, (230, 230, 230)), (10, largeur + 9))
        pygame.display.flip()
        horloge.tick(fps)

        n_frames += 1
        if max_frames is not None and n_frames >= max_frames:
            en_cours = False

    pygame.quit()
    if gif is not None:
        save_gif(frames, gif, fps)
    return scores
