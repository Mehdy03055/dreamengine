"""Poids pré-entraînés : `dream export` les rassemble, `dream download` les installe (D-046).

L'archive d'un jeu ne contient que ce qu'il faut pour jouer et évaluer : les poids EMA du world
model, le modèle récompense/fin, les réglages du rêve et l'agent. Ni optimiseur ni données : une
personne qui la télécharge peut lancer `dream play` sans avoir collecté ni entraîné quoi que ce soit.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from dreamengine.agent.train import MEILLEUR
from dreamengine.world_model.train import CHECKPOINT


def _alleger(chemin: Path, cles: tuple[str, ...]) -> bytes:
    ckpt = torch.load(chemin, map_location="cpu", weights_only=False)
    tampon = io.BytesIO()
    torch.save({k: ckpt[k] for k in cles if k in ckpt}, tampon)
    return tampon.getvalue()


def contenu_exportable(run_dir: Path) -> dict[str, bytes]:
    """Fichiers de l'archive (chemin relatif dans runs/<jeu>/ -> contenu)."""
    run_dir = Path(run_dir)
    wm, re_, ag = run_dir / "world_model", run_dir / "reward_end", run_dir / "agent"
    for requis in (wm / CHECKPOINT, re_ / CHECKPOINT):
        if not requis.exists():
            raise FileNotFoundError(f"{requis} manquant : lancer d'abord dream train")
    fichiers = {
        f"world_model/{CHECKPOINT}": _alleger(wm / CHECKPOINT, ("step", "ema", "config", "num_actions")),
        f"reward_end/{CHECKPOINT}": _alleger(re_ / CHECKPOINT, ("step", "model", "config", "num_actions")),
    }
    if (wm / "dream.json").exists():
        fichiers["world_model/dream.json"] = (wm / "dream.json").read_bytes()
    agent = ag / MEILLEUR if (ag / MEILLEUR).exists() else ag / CHECKPOINT
    if agent.exists():  # l'agent est facultatif : `dream play` n'en a pas besoin
        fichiers[f"agent/{MEILLEUR}"] = _alleger(agent, ("step", "model", "config", "num_actions"))
    return fichiers


def sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with Path(chemin).open("rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def exporter(run_dir: Path, archive: Path) -> dict[str, Any]:
    """Écrit l'archive `.tar.gz` des poids d'un jeu ; renvoie son empreinte, sa taille et son contenu."""
    fichiers = contenu_exportable(run_dir)
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Dates fixes, dans l'archive comme dans la compression : même contenu, même empreinte.
    with (
        archive.open("wb") as brut,
        gzip.GzipFile(filename="", mode="wb", fileobj=brut, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for nom, donnees in sorted(fichiers.items()):
            info = tarfile.TarInfo(nom)
            info.size, info.mtime = len(donnees), 0
            tar.addfile(info, io.BytesIO(donnees))
    return {
        "archive": archive,
        "sha256": sha256(archive),
        "octets": archive.stat().st_size,
        "fichiers": sorted(fichiers),
    }


def telecharger(
    url: str, empreinte: str, run_dir: Path, progression: Callable[[int, int | None], None] | None = None
) -> list[str]:
    """Télécharge l'archive, vérifie son empreinte SHA-256, puis l'extrait dans `run_dir`."""
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "poids.tar.gz"
        with urllib.request.urlopen(url) as reponse, local.open("wb") as f:
            total = reponse.headers.get("Content-Length")
            recu = 0
            while bloc := reponse.read(1 << 20):
                f.write(bloc)
                recu += len(bloc)
                if progression is not None:
                    progression(recu, int(total) if total else None)
        obtenue = sha256(local)
        if obtenue != empreinte:
            raise ValueError(f"empreinte inattendue : {obtenue} au lieu de {empreinte} (fichier corrompu ou modifié)")
        run_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(local, "r:gz") as tar:
            noms = tar.getnames()
            tar.extractall(run_dir, filter="data")  # refuse les chemins qui sortiraient de run_dir
    return noms


def deja_installe(run_dir: Path) -> bool:
    return (Path(run_dir) / "world_model" / CHECKPOINT).exists()
