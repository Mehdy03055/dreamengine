"""Serveur de `dream play` : FastAPI + WebSocket (cahier des charges, §6.5).

Le navigateur envoie l'action courante ; le serveur fait avancer le rêve d'un pas et renvoie l'image
générée en PNG, précédée d'un message JSON (score prédit, fin prédite, vitesse de génération).
Une partie commence sur les 4 premières images d'un vrai épisode de validation tiré au hasard.
"""

from __future__ import annotations

import asyncio
import io
import time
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


class DreamSession:
    """Une partie dans le rêve : départ sur un vrai épisode, score cumulé prédit, fin prédite."""

    def __init__(self, env: DreamEnv, index: EpisodeIndex, n_actions: int, seed: int | None = None) -> None:
        self.env, self.index, self.n_actions = env, index, n_actions
        self.departs = [e for e in index.entries("val") if e["length"] >= 3] or [
            e for e in index.entries() if e["length"] >= 3
        ]
        if not self.departs:
            raise ValueError("aucun épisode d'au moins 3 transitions pour démarrer le rêve")
        self.rng = np.random.default_rng(seed)
        self.score, self.pas, self.fin, self.fps = 0, 0, False, None

    def reset(self) -> np.ndarray:
        entree = self.departs[int(self.rng.integers(len(self.departs)))]
        ep = self.index.load_episode(entree)
        image = self.env.reset(ep.frames[None, :4], ep.actions[None, :3].astype(np.int64))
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
