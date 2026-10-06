# DreamEngine

> Un jeu qui tourne dans un réseau de neurones, et un agent qui apprend dans ses rêves.

DreamEngine transforme un jeu 2D simple en un monde entièrement simulé par un réseau de neurones : un *world model* de diffusion (formalisme EDM) génère chaque image à partir des images précédentes et de l'action du joueur. On y joue dans le navigateur, sans moteur de jeu. DreamEngine entraîne ensuite un agent **uniquement dans ce monde simulé** (le « rêve ») et mesure ses performances dans le vrai jeu.

**Question de recherche :** quel est l'écart de performance entre un agent entraîné à 100 % dans le rêve et le même agent évalué dans le vrai jeu, et d'où vient cet écart (dérive du world model, récompenses mal prédites, failles exploitées par l'agent) ?

## Statut

Semaine 3 terminée. Les world models de Snake et de Breakout rêvent de façon cohérente sur 200 pas, à plus de 40 images/s, et Snake se joue dans le navigateur (`dream play`). Un agent entraîné **uniquement dans le rêve** bat nettement le hasard dans le vrai jeu, sur 100 parties à graines fixes : Snake +10,1 pommes par partie (hasard −0,9, heuristique +49,3), Breakout +18,9 briques sur 32 (hasard +0,3, heuristique +28,4). Semaine 4 : analyse des écarts entre rêve et réalité, mode `dream compare`, rapport final.

- [`docs/CAHIER_DES_CHARGES.pdf`](docs/CAHIER_DES_CHARGES.pdf) : le cahier des charges (source de vérité)
- [`docs/PLAN.md`](docs/PLAN.md) : le plan de réalisation ; [`docs/SEMAINE3.md`](docs/SEMAINE3.md) : le plan détaillé de la dernière semaine terminée
- [`docs/DECISIONS.md`](docs/DECISIONS.md) : chaque choix de conception, expliqué
- [`docs/GUIDE_DREAMENGINE.pdf`](docs/GUIDE_DREAMENGINE.pdf) : guide pour comprendre le projet et ses concepts

<p align="center">
  <img src="docs/gifs/snake.gif" width="256" alt="Snake joué par la politique heuristique">
  <img src="docs/gifs/breakout.gif" width="256" alt="Breakout joué par la politique heuristique">
</p>
<p align="center"><em>Les deux vrais jeux, joués par la politique heuristique de collecte.</em></p>

## Démarrage rapide

Prérequis : Python 3.11+ et [uv](https://docs.astral.sh/uv/). Sous Windows, travailler dans WSL2 (voir [`docs/SEMAINE0.md`](docs/SEMAINE0.md)).

```bash
uv sync                                               # installe tout
uv run dream human --game snake                       # jouer au clavier (flèches, R, Échap)
uv run dream record --game snake --transitions 50000  # collecter des épisodes dans runs/snake/data/
uv run dream train --game snake                       # world model, modèle récompense/fin, mesure de la dérive
uv run dream play --game snake                        # jouer dans le rêve, dans le navigateur
uv run dream agent --game snake                       # entraîner un agent uniquement dans le rêve
uv run dream eval --game snake                        # l'évaluer dans le vrai jeu : runs/snake/report.md
uv run pytest                                         # lancer les tests
```

## Commandes

| Commande | Rôle |
|---|---|
| `dream human --game snake` | Jouer au vrai jeu au clavier |
| `dream record --game snake` | Collecter des épisodes (images, actions, récompenses, fins) |
| `dream train --game snake` | Entraîner le world model de diffusion et le modèle récompense/fin |
| `dream play --game snake` | Jouer dans le navigateur, chaque image étant générée par le réseau |
| `dream agent --game snake` | Entraîner un agent uniquement dans le rêve |
| `dream eval --game snake` | Évaluer l'agent dans le vrai jeu et générer un rapport |
| `dream compare --game snake` | Rêve et vrai jeu côte à côte avec les mêmes actions (semaine 4) |

## Stack

Python 3.11+ · uv · PyTorch 2.x (CUDA, bf16) · Gymnasium · Pygame · FastAPI + WebSocket · Typer · Pydantic · TensorBoard · pytest

## Plan

| Semaine | Livrables |
|---|---|
| 1 | Squelette, CLI, Snake et Breakout jouables, collecte (~1 M transitions/jeu), tests |
| 2 | World model, modèle récompense/fin, métriques de dérive, `dream play` (≥ 15 FPS, cohérent sur 200 pas) |
| 3 | Agent dans le rêve, `dream agent`, `dream eval` sur les 2 jeux |
| 4 | Analyse des échecs, mode compare, README avec GIF, rapport technique |

## Inspirations

- Alonso et al., *Diffusion for World Modeling: Visual Details Matter in Atari* (DIAMOND), NeurIPS 2024
- Valevski et al., *Diffusion Models Are Real-Time Game Engines* (GameNGen), 2024
- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM), 2022
