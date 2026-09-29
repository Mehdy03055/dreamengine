# DreamEngine : plan de réalisation

> Ce document découle de [`CAHIER_DES_CHARGES.pdf`](CAHIER_DES_CHARGES.pdf), qui reste la source de vérité. En cas de désaccord entre les deux, c'est le cahier des charges qui prime.
> **Statut : proposition, à valider par Mohamed avant tout code.**

Règles de travail (rappel du cahier des charges, §0) :

- Chaque étape se termine par un **test qui passe ou une commande qui s'exécute**, et donne lieu à **un commit**.
- Chaque choix de conception non trivial est consigné dans `docs/DECISIONS.md` (quoi, pourquoi, alternatives écartées).
- Au début de chaque semaine, le plan de la semaine est revu et validé avant d'implémenter.
- Tout critère d'acceptation menacé est signalé tôt, avec une option de repli.

---

## Semaine 0 : état des lieux (avant tout code)

### Matériel disponible

| Machine | Caractéristiques | Rôle |
|---|---|---|
| **MSI Cyborg 15 A13V** (PC portable Windows) | Intel Core 13<sup>e</sup> gén., 16 Go de RAM, **GeForce RTX 4050 Laptop (6 Go)** ou **RTX 4060 Laptop (8 Go)** selon la variante (A13VE / A13VF), à confirmer avec `nvidia-smi` | Machine cible : entraînements complets, mesure des 15 FPS, démo |
| MacBook (Apple M2) | 8 Go de RAM partagée, GPU Apple (MPS), ~11 Go de disque libre | Développement d'appoint : jeux, CLI, collecte, tests, entraînements courts de vérification |

Le code choisit automatiquement le matériel (`cuda` > `mps` > `cpu`). La RTX 40xx (architecture Ada) gère nativement le bf16 et `torch.compile`, qui fonctionne sous Linux (WSL2) mais mal sous Windows natif. Un U-Net d'environ 4 M de paramètres en 64×64 tient largement dans 6 Go de VRAM.

**Précautions propres au portable :** entraîner branché sur secteur, en mode performance (MSI Center) et en surveillant la température (`nvidia-smi -l 5`). WSL2 ne prend par défaut que 50 % de la RAM : prévoir un `.wslconfig` pour lui en donner environ 12 Go.

### Étapes

À faire **sur le MSI**.

| # | Étape | Vérification |
|---|---|---|
| 0.1 | Inventaire matériel : `nvidia-smi`, version CUDA du pilote, VRAM, RAM, espace disque libre, version de Windows (10 ou 11) | Résultats notés dans `docs/DECISIONS.md` |
| 0.2 | Installer WSL2 Ubuntu, vérifier que le GPU y est visible (`nvidia-smi` dans WSL) | `python -c "import torch; print(torch.cuda.is_available())"` renvoie `True` |
| 0.3 | Vérifier WSLg (fenêtres graphiques depuis WSL, requis pour `dream human` en Pygame) | Une fenêtre Pygame de test s'ouvre depuis WSL |
| 0.4 | Installer `uv` et `gh`, cloner le dépôt | `uv --version`, `git pull` fonctionne |
| 0.5 | Ajuster les tailles de modèle et de batch en fonction de la VRAM | Tableau « VRAM → batch / canaux U-Net » dans `DECISIONS.md` |

**Repli :** si WSLg n'est pas disponible (Windows 10 ancien), `dream human` tourne en Python Windows natif (le code est portable), et tout le reste tourne dans WSL.

---

## Architecture

### Flux de données

```
 vrai jeu (Gymnasium)            dream record            runs/<jeu>/data/*.npz + index.json
 ────────────────────  ───────────────────────────▶  (images uint8, actions, récompenses, fins)
                                                                     │
                                          dream train                ▼
                     ┌──────────────────────────────────────────────────────┐
                     │ world model de diffusion (EDM, U-Net ~4 M param.)     │
                     │   entrée : 4 images + 4 actions → image t+1           │
                     │ modèle récompense/fin (CNN + LSTM)                    │
                     └──────────────────────────────────────────────────────┘
                          │                         │
              dream play  ▼                         ▼  dream agent
     navigateur ⇄ WebSocket ⇄ rêve       acteur-critique entraîné dans le rêve (H = 15)
                                                    │
                                        dream eval  ▼
                                   100 parties dans le vrai jeu → report.md
                                   dream compare : rêve | vrai jeu côte à côte
```

### Modules (structure imposée par le cahier des charges, §5)

| Module | Responsabilité | Dépend de |
|---|---|---|
| `games/base.py` | Contrat de jeu : `reset(seed)`, `step(a)`, rendu RGB 64×64 uint8, actions discrètes, déterminisme | Gymnasium |
| `games/snake.py`, `games/breakout.py` | Les 2 jeux, rendus directement en NumPy (rapide, sans fenêtre) | `base` |
| `games/registry.py` | `nom → classe de jeu` ; ajouter un jeu = 1 fichier de jeu + 1 YAML | — |
| `config.py` (ajout) | Schémas Pydantic des YAML (`configs/<jeu>.yaml`) | Pydantic |
| `data/collect.py` | Politiques aléatoire / scriptée / scriptée bruitée, boucle de collecte | `games` |
| `data/storage.py` | Écriture et lecture `.npz` par épisode et `index.json`, split train/val par épisode | NumPy |
| `data/dataset.py` | Échantillons `(4 images, 4 actions) → image suivante, récompense, fin` pour PyTorch | `storage` |
| `world_model/unet.py` | U-Net 2D avec normalisation adaptative conditionnée par les actions et le niveau de bruit | PyTorch |
| `world_model/diffusion.py` | Formalisme EDM : préconditionnement, perte, échantillonneur d'Euler (3 pas) | `unet` |
| `world_model/reward_end.py` | CNN + LSTM : récompense (−1 / 0 / +1) et fin (binaire) | PyTorch |
| `world_model/train.py` | Boucle d'entraînement : AdamW, bf16, checkpoints, TensorBoard, vidéos de rollouts | tout ce qui précède |
| `agent/actor_critic.py` | Encodeur CNN partagé + LSTM, tête politique et tête valeur | PyTorch |
| `agent/imagination.py` | Déroule H pas dans le rêve à partir d'un contexte réel | `world_model` |
| `agent/train.py` | REINFORCE + baseline, λ-returns, bonus d'entropie | `imagination` |
| `eval/drift.py` | MSE / SSIM à 1 pas, courbes de dérive à 50 / 100 / 200 pas | `world_model`, `data` |
| `eval/real_env_eval.py` | 100 parties à seeds fixes, IC 95 % par bootstrap | `games`, `agent` |
| `eval/report.py` | Rapport Markdown, graphiques, GIF des « exploits du rêve » | `eval` |
| `play/server.py`, `play/static/index.html` | FastAPI + WebSocket, page HTML unique, mode compare | `world_model`, `games` |
| `cli.py` | Commande Typer `dream` et ses 7 sous-commandes | tout |

Les sorties vont dans `runs/<jeu>/` (données, checkpoints, logs, rapport), un dossier ignoré par git.

---

## Semaine 1 : fondations, jeux, collecte

**Critère d'acceptation :** `dream human` fonctionne sur les 2 jeux, `dream record` produit environ 1 M de transitions par jeu, et les tests passent.

| # | Étape | Vérification (fin d'étape = commit) |
|---|---|---|
| 1.1 | `pyproject.toml` (uv, Python 3.11+, PyTorch CUDA sous Linux/WSL et CPU/MPS sous macOS), paquet `dreamengine`, point d'entrée `dream`, pytest, ruff | `uv sync && uv run dream --help` |
| 1.2 | `DECISIONS.md` initial, schéma Pydantic des configs, `configs/snake.yaml` et `configs/breakout.yaml` | Test : les 2 YAML se chargent et une clé invalide est rejetée |
| 1.3 | `games/base.py` et `registry.py`, plus une **suite de tests de conformité générique** que tout jeu enregistré doit passer (forme et dtype de l'observation, `action_space`, déterminisme à seed fixée, `terminated` / `truncated`) | La suite existe et tourne sur un jeu factice |
| 1.4 | `games/snake.py` : grille 16×16, 4 px par case, 5 actions, +1 par pomme, −1 à la mort, `truncated` à 1 000 pas, tête d'une couleur distincte du corps | Suite de conformité ; tests unitaires (manger, mourir contre un mur ou contre soi, longueur) |
| 1.5 | `games/breakout.py` : raquette, balle d'au moins 2×2 px, rangées de briques, 3 actions, +1 par brique, une vie | Suite de conformité ; tests (rebond, casse d'une brique, perte de la balle, victoire) |
| 1.6 | `dream human --game <jeu>` : fenêtre Pygame agrandie, clavier → actions, score affiché | Lancement manuel sur les 2 jeux, puis capture GIF |
| 1.7 | `data/collect.py` : politiques aléatoire (40 %), heuristique (40 %) et heuristique bruitée ε = 0,3 (20 %). Snake heuristique : plus court chemin (BFS) vers la pomme en évitant le corps. Breakout : suivre la balle | Test : l'heuristique bat nettement l'aléatoire sur 20 parties |
| 1.8 | `data/storage.py` : `.npz` compressé par épisode, `index.json`, split 95/5 **par épisode**, ajout ultérieur d'épisodes (collecte itérative) | Tests : aller-retour écriture/lecture, aucun épisode à la fois en train et en val, ajout sans casser l'index |
| 1.9 | `dream record --game <jeu> --transitions N`, avec collecte en parallèle sur plusieurs processus et barre de progression | Petite collecte en test ; mesure du débit (transitions/s) |
| 1.10 | `data/dataset.py` : fenêtres glissantes (4 contextes + cible), statistiques sur les événements rares | Test : formes, alignement image/action/récompense vérifié à la main sur un épisode |
| 1.11 | Collecte complète : environ 1 M de transitions par jeu | Taille disque, nombre d'épisodes, répartition des politiques et des événements rares notés dans `DECISIONS.md` |

---

## Semaine 2 : world model et `dream play`

**Critère d'acceptation :** Snake jouable dans le navigateur à au moins 15 FPS, cohérent sur 200 pas.
**Point de contrôle :** si ce critère n'est pas atteint, la semaine 2 est prolongée au lieu de passer à l'agent.

| # | Étape | Vérification |
|---|---|---|
| 2.1 | `unet.py` : U-Net d'environ 4 M de paramètres, contexte de 4 images concaténé sur les canaux, embeddings d'actions et du niveau de bruit injectés par normalisation adaptative | Test : formes et nombre de paramètres |
| 2.2 | `diffusion.py` : préconditionnement EDM (c_skip, c_out, c_in, c_noise), perte pondérée, échantillonneur d'Euler à `n` pas (3 par défaut) | Test : sur-apprentissage d'un mini-batch (la perte tend vers 0) |
| 2.3 | Augmentation par bruit des images de contexte pendant l'entraînement | Documenté dans `DECISIONS.md` |
| 2.4 | `world_model/train.py` : AdamW, bf16, checkpoints, TensorBoard (pertes, vidéos de rollouts sur la validation tous les N pas) | Court entraînement de fumée sans erreur |
| 2.5 | `reward_end.py` : CNN + LSTM, sur-échantillonnage des transitions rares, perte pondérée par classe | F1 sur les événements rares mesuré sur la validation |
| 2.6 | `eval/drift.py` : MSE et SSIM à 1 pas ; rollouts de 50, 100 et 200 pas qui rejouent les actions d'épisodes de validation ; courbe erreur/horizon ; vidéos | **Seuil de « cohérence » à 200 pas fixé et justifié ici** |
| 2.7 | Entraînement complet sur Snake | Critère de dérive et inspection visuelle des vidéos |
| 2.8 | Mesure des FPS en conditions de jeu ; optimisations si besoin (bf16, `torch.compile`, moins de pas, U-Net plus petit) | ≥ 15 FPS en 64×64 |
| 2.9 | `play/server.py` et `index.html` : WebSocket bidirectionnel, touche courante envoyée à 15-20 Hz, image PNG en retour, affichage ×8 `pixelated`, score prédit, FPS, bouton de réinitialisation, contexte initial tiré d'un épisode réel | Jeu dans le navigateur, puis GIF |
| 2.10 | Entraînement sur Breakout | Mêmes métriques |

---

## Semaine 3 : agent dans le rêve et évaluation

**Critère d'acceptation :** l'agent du rêve bat la politique aléatoire dans le vrai jeu, sur les 2 jeux (100 parties, IC 95 % disjoints).

| # | Étape | Vérification |
|---|---|---|
| 3.1 | `actor_critic.py` : encodeur CNN partagé + LSTM, têtes politique et valeur | Test : formes, état LSTM correctement réinitialisé |
| 3.2 | `imagination.py` : contexte réel tiré du dataset, H = 15 pas dans le world model, récompenses et fins prédites | Test : trajectoire de longueur H, masque de fin correct |
| 3.3 | `agent/train.py` : REINFORCE + baseline de valeur, λ-returns (λ = 0,95, γ = 0,985), bonus d'entropie | Test : λ-returns comparés à un calcul fait à la main |
| 3.4 | **Test « rêve pur »** : pendant `dream agent`, tout appel à `step()` d'un vrai jeu fait échouer le test | Le test passe |
| 3.5 | `eval/real_env_eval.py` : 100 parties à seeds fixes ; politiques aléatoire, scriptée et agent ; moyenne, écart-type, IC 95 % par bootstrap | Test : bootstrap déterministe à seed fixée |
| 3.6 | `eval/report.py` : `runs/<jeu>/report.md` avec tableaux et graphiques | Rapport généré |
| 3.7 | Snake : entraînement et évaluation | IC disjoints face à l'aléatoire |
| 3.8 | Breakout : entraînement et évaluation | IC disjoints face à l'aléatoire |

**Repli si l'agent ne bat pas l'aléatoire :** diagnostiquer d'abord le modèle récompense/fin (F1), puis la dérive à H = 15, puis ajuster l'entropie ou le taux d'apprentissage. Collecte itérative en dernier recours.

---

## Semaine 4 : analyse, démo, finition

**Critère d'acceptation :** une personne extérieure installe le projet et lance `dream play` en moins de 10 minutes en suivant le README.

| # | Étape | Vérification |
|---|---|---|
| 4.1 | Détection des « exploits du rêve » : récompense prédite par le rêve mais absente du vrai jeu sur la même séquence d'actions ; GIF de ces cas | Section dédiée dans le rapport |
| 4.2 | `dream compare` : rêve et vrai jeu côte à côte, mêmes actions (humain ou agent) | Vidéo de démo principale |
| 4.3 | `docs/REPORT.md` : réponse à la question de recherche (écart rêve/réalité et ses causes) | Relecture |
| 4.4 | README : démarrage rapide, GIF, `--help` utile sur chaque commande | — |
| 4.5 | Test d'installation sur une machine propre (nouvelle distribution WSL ou conteneur) | Chronométré, moins de 10 minutes |
| 4.6 | Bonus si le temps le permet : collecte itérative (rêve pur contre rêve itératif) | — |

---

## Questions à trancher avant de coder

1. **Un fichier `.npz` par épisode et beaucoup d'épisodes courts.** Avec la politique aléatoire, les parties de Snake durent souvent une dizaine de pas : 1 M de transitions peut représenter plus de 50 000 fichiers. Est-ce acceptable, ou faut-il regrouper les épisodes par lots de fichiers ? L'index JSON et le split par épisode resteraient inchangés.
2. **Volume et RAM.** 1 M d'images 64×64×3 en uint8 représentent environ 12 Go non compressés par jeu. Proposition : les `.npz` restent la source de vérité, et l'entraînement lit un cache `memmap` dérivé (une conversion unique) plutôt que de tout charger en RAM ou de décompresser à chaque échantillon.
3. **Snake, action « rien » et demi-tour.** Proposition : « rien » conserve la direction courante, et un demi-tour direct est ignoré (traité comme « rien »).
4. **Breakout, plusieurs briques cassées en un pas.** La récompense est une classe dans {−1, 0, +1}. Proposition : la physique garantit au plus une brique cassée par pas.
5. **Fin de partie.** Le modèle récompense/fin apprend `terminated` (mort, victoire), pas `truncated` (limite de 1 000 pas). Proposition confirmée ?
6. **Licence du dépôt** (MIT ?) et vérification de la licence de DIAMOND avant toute inspiration directe.
7. **Variante exacte du MSI** (RTX 4050 6 Go ou RTX 4060 8 Go) et **version de Windows** (le Cyborg est normalement livré sous Windows 11, ce qui règle la question de WSLg).

## Risques suivis

| Risque | Signal d'alerte | Parade |
|---|---|---|
| Dérive du rêve | Courbe erreur/horizon qui explose avant 200 pas | Augmentation par bruit, contexte plus long, plus d'états rares |
| Événements rares mal prédits | F1 faible sur pomme, mort ou brique | Rééquilibrage, sur-échantillonnage |
| Moins de 15 FPS | Mesure de l'étape 2.8 | Moins de pas, bf16, `torch.compile`, U-Net plus petit |
| Agent qui exploite le rêve | Écart entre récompense prédite et récompense réelle | C'est un résultat : le mesurer et le documenter |
| VRAM insuffisante | OOM en semaine 2 | Batch plus petit, accumulation de gradient, moins de canaux |
| Frictions Windows/CUDA | Semaine 0 | WSL2, code portable |
