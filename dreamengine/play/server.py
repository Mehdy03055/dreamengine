"""Serveur de `dream play` : FastAPI + WebSocket (cahier des charges, §6.5).

Le navigateur envoie l'action courante ; le serveur fait avancer le rêve d'un pas et renvoie l'image
générée en PNG, précédée d'un message JSON (score prédit, fin prédite, vitesse de génération).
Une partie commence sur les 4 premières images d'un vrai épisode de validation tiré au hasard ; sans
données de collecte (poids téléchargés), sur la première image d'une vraie partie, répétée (D-015).
"""

from __future__ import annotations

import asyncio
import io
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from PIL import Image

from dreamengine.data.storage import EpisodeIndex
from dreamengine.world_model.dream import DreamEnv

STATIC = Path(__file__).parent / "static"
# Noms de touches Pygame (keymap des jeux) -> valeurs de `KeyboardEvent.key` dans le navigateur.
TOUCHES_NAVIGATEUR = {"up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight", "space": " "}


def png(image: np.ndarray) -> bytes:
    tampon = io.BytesIO()
    Image.fromarray(image).save(tampon, format="PNG")
    return tampon.getvalue()


Depart = Callable[[np.random.Generator], tuple[np.ndarray, np.ndarray]]  # -> images (4, H, W, 3), touches (3,)


def departs_donnees(index: EpisodeIndex) -> Depart:
    """Départs sur les 4 premières images d'un vrai épisode (de validation si possible)."""
    departs = [e for e in index.entries("val") if e["length"] >= 3] or [e for e in index.entries() if e["length"] >= 3]
    if not departs:
        raise ValueError("aucun épisode d'au moins 3 transitions pour démarrer le rêve")

    def depart(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        ep = index.load_episode(departs[int(rng.integers(len(departs)))])
        return ep.frames[:4], ep.actions[:3].astype(np.int64)

    return depart


def departs_jeu(make_env: Callable[[], Any]) -> Depart:
    """Départs sans données : la première image d'une vraie partie, répétée, avec la touche « rien »."""
    env = make_env()

    def depart(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        premiere = env.reset(seed=int(rng.integers(2**31 - 1)))[0]
        return np.repeat(premiere[None], 4, axis=0), np.zeros(3, dtype=np.int64)

    return depart


class DreamSession:
    """Une partie dans le rêve : départ sur une vraie image, score cumulé prédit, fin prédite."""

    def __init__(self, env: DreamEnv, depart: Depart, n_actions: int, seed: int | None = None) -> None:
        self.env, self.depart, self.n_actions = env, depart, n_actions
        self.rng = np.random.default_rng(seed)
        self.score, self.pas, self.fin, self.fps = 0, 0, False, None

    def reset(self) -> np.ndarray:
        images, touches = self.depart(self.rng)
        image = self.env.reset(images[None], touches[None])
        self.score, self.pas, self.fin = 0, 0, False
        return image[0].cpu().numpy()

    def step(self, action: int) -> np.ndarray:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action invalide : {action}")
        debut = time.perf_counter()
        image, recompense, fin = self.env.step([action])
        image = image[0].cpu().numpy()
        duree = time.perf_counter() - debut
        self.fps = 1 / duree if self.fps is None else 0.8 * self.fps + 0.2 / duree  # moyenne glissante
        self.score += int(recompense[0])
        self.pas += 1
        self.fin = bool(fin[0])
        return image

    def etat(self) -> dict[str, Any]:
        return {"score": self.score, "pas": self.pas, "fin": self.fin, "fps_generation": self.fps}


def create_app(session: DreamSession, game: str, action_names: list[str], keymap: dict[str, int], fps: int):
    app = FastAPI(title=f"DreamEngine : {game}")
    verrou = asyncio.Lock()  # un seul rêve sur le GPU : les pas sont traités l'un après l'autre

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/config")
    def config() -> dict[str, Any]:
        touches = {TOUCHES_NAVIGATEUR.get(nom, nom): action for nom, action in keymap.items()}
        return {"jeu": game, "actions": action_names, "touches": touches, "fps": fps}

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        try:
            while True:
                message = await socket.receive_json()
                async with verrou:
                    try:
                        if message.get("type") == "reset":
                            image = await asyncio.to_thread(session.reset)
                        elif message.get("type") == "step":
                            image = await asyncio.to_thread(session.step, int(message.get("action", 0)))
                        else:
                            raise ValueError(f"message inconnu : {message.get('type')}")
                    except ValueError as e:
                        await socket.send_json({"erreur": str(e)})
                        continue
                await socket.send_json(session.etat())
                await socket.send_bytes(png(image))
        except WebSocketDisconnect:
            pass

    return app
