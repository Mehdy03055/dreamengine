# Semaine 1 : plan détaillé

> **Statut : validé par Mohamed le 02/10/2026** (questions A, B et C : propositions retenues, voir D-014 à D-016).
> **Terminée le 02/10/2026** : étapes 1.1 à 1.10 faites, collecte complète sur le MSI (bilan en fin de `DECISIONS.md`).
> Découle de [`PLAN.md`](PLAN.md) (étapes 1.1 à 1.10) et tient compte de la semaine 0 et des décisions D-001 à D-013 de [`DECISIONS.md`](DECISIONS.md).

**Critère d'acceptation (cahier des charges, §7) :** `dream human` fonctionne sur les 2 jeux, `dream record` produit environ 1 M de transitions par jeu, et les tests passent.

## Qui fait quoi

La semaine 1 ne demande pas de GPU : les jeux, la CLI, la collecte et les tests tournent sur CPU.

- **Claude** écrit le code, les tests et `DECISIONS.md` dans une session cloud, et pousse un commit par étape. Chaque étape est vérifiée avant le commit (`uv run pytest`, `uv run ruff check`).
- **Mohamed** intervient sur le MSI seulement pour ce qui demande ses yeux et ses mains : jouer avec `dream human` (étape 1.6), lancer la collecte complète (étape 1.9) et vérifier le résultat. Chaque fois, une seule commande à copier-coller.

## Les étapes

### 1.1 Squelette du paquet

- `pyproject.toml` géré par uv : paquet `dreamengine`, commande `dream`, Python 3.11 ou plus (3.12 épinglé dans `.python-version`, la version d'Ubuntu 24.04).
- Dépendances de la semaine : `numpy`, `gymnasium`, `pygame`, `typer`, `pydantic`, `pyyaml`, `pillow` (GIF). Outils de développement : `pytest`, `ruff`.
- PyTorch n'arrive qu'à l'étape 1.10, la seule qui en a besoin. La version de PyPI convient partout : CUDA 13 sous WSL (vérifié en semaine 0), MPS sur le Mac. Aucun index spécial n'est nécessaire.
- `dream --help` liste les 7 sous-commandes. Celles des semaines suivantes répondent clairement « disponible en semaine N » au lieu de planter.
- **Vérification :** `uv sync && uv run dream --help`.

### 1.2 Configurations

- `config.py` : schémas Pydantic stricts (une clé inconnue est une erreur, pas un avertissement silencieux).
- `configs/snake.yaml` et `configs/breakout.yaml` : paramètres du jeu, de la collecte (transitions, mélange, ε), du découpage train/val, et la cadence du mode humain.
- `docs/DECISIONS.md` reçoit les décisions de la semaine au fil des étapes.
- **Vérification :** test que les 2 YAML se chargent et qu'une clé invalide est rejetée.

### 1.3 Interface de jeu et suite de conformité

- `games/base.py` : classe de base `gymnasium.Env`. Observation RGB 64×64 `uint8`, actions discrètes, déterminisme à seed fixée (`np.random.Generator` créé dans `reset(seed)`).
- Chaque jeu fournit aussi, dans son propre fichier :
  - sa politique heuristique, qui a besoin de l'état interne du jeu ;
  - sa table de touches pour le mode humain ;
  - le nom de ses actions.

  Ainsi, **ajouter un jeu = un fichier de jeu + un YAML**, comme l'exige le cahier des charges : rien à modifier dans `collect.py` ni dans la CLI.
- `games/registry.py` : nom du jeu → classe.
- `tests/test_conformite.py` : une suite paramétrée sur **tous les jeux enregistrés**, qui vérifie :
  - forme et type de l'observation ;
  - `action_space` ;
  - déterminisme : même seed et mêmes actions donnent des images identiques ;
  - cohérence de `terminated` et `truncated` ;
  - récompenses dans {−1, 0, +1} ;
  - aucune erreur sur 1 000 pas aléatoires.
- **Vérification :** la suite tourne sur un jeu factice.

### 1.4 Snake

| Élément | Choix |
|---|---|
| Grille | 16×16 cases de 4×4 pixels ; les bords sont des murs |
| Couleurs | Fond noir, corps vert, tête jaune, pomme rouge (franches et contrastées, cahier des charges §6.1) |
| Départ | Serpent de 3 cases au centre, direction aléatoire selon la seed, pomme sur une case libre aléatoire |
| Actions | 0 rien, 1 haut, 2 bas, 3 gauche, 4 droite ; demi-tour ignoré (D-009) |
| Récompenses | +1 par pomme, −1 à la mort |
| Fin | `terminated` à la mort (mur ou corps) ou si le serpent remplit la grille ; `truncated` à 1 000 pas |
| Heuristique | Plus court chemin (BFS) vers la pomme en évitant le corps ; sans chemin, la case libre qui laisse le plus d'espace accessible |

- **Vérification :** suite de conformité, plus des tests unitaires (manger fait grandir, mourir contre un mur, mourir contre soi, demi-tour ignoré).

### 1.5 Breakout simplifié

| Élément | Choix |
|---|---|
| Écran | 64×64 pixels, positions entières (déterminisme exact) |
| Briques | 4 rangées de 8 briques de 8×3 pixels, une couleur par rangée |
| Raquette | 10×2 pixels en bas, 2 pixels par pas |
| Balle | 2×2 pixels, blanche ; l'angle de rebond dépend de l'endroit où elle touche la raquette (sinon l'agent n'a aucun contrôle) |
| Actions | 0 rien, 1 gauche, 2 droite |
| Récompenses | +1 par brique, au plus une par pas (D-010) |
| Fin | `terminated` si la balle est perdue (une vie) ou si toutes les briques sont cassées ; `truncated` à 1 000 pas (voir question A) |
| Heuristique | Suivre la balle horizontalement |

- **Vérification :** suite de conformité, plus des tests (rebond sur un mur, rebond sur la raquette, casse d'une brique, perte de la balle, victoire).

### 1.6 `dream human`

- Fenêtre Pygame de 512×512 (×8, pixels nets), touches fléchées → actions, score et nombre de pas affichés, `R` pour recommencer, `Échap` pour quitter.
- Cadence fixe depuis le YAML : 10 pas/s pour Snake, 15 pas/s pour Breakout. L'action jouée à chaque pas est la touche maintenue, sinon « rien ».
- Option `--gif chemin.gif` pour enregistrer la partie (GIF du README).
- **Vérification (Mohamed, sur le MSI) :** jouer une partie de chaque jeu et dire si c'est jouable et lisible. Puis un GIF de chaque.

### 1.7 Politiques de collecte

- `data/collect.py` : politiques aléatoire, heuristique et heuristique bruitée (ε = 0,3).
- Mélange compté en transitions (D-012) : avant chaque épisode, on choisit la politique la plus en retard sur sa part cible. Le mélange final est exact à une longueur d'épisode près.
- **Vérification :** test que l'heuristique bat nettement l'aléatoire sur 20 parties de chaque jeu, et que le mélange respecte 40/40/20 à 2 % près.

### 1.8 Stockage

- `runs/<jeu>/data/episodes/ep_000123.npz` : `frames [T+1, 64, 64, 3]` (l'image initiale plus une par pas), `actions [T]`, `rewards [T]`, `terminated [T]`, `truncated [T]`.
- `runs/<jeu>/data/index.json` : pour chaque épisode, son fichier, sa longueur, sa politique, son score et son split.
- Split 95/5 **par épisode** et stable : il dépend d'un hachage de l'identifiant de l'épisode. Ajouter des épisodes plus tard (collecte itérative) ne déplace donc jamais un épisode existant de train vers val.
- Écriture atomique de l'index (fichier temporaire puis renommage) : une collecte interrompue ne corrompt rien.
- **Vérification :** tests d'aller-retour écriture/lecture, aucun épisode à la fois en train et en val, ajout d'épisodes sans casser l'index existant.

### 1.9 `dream record`

- `dream record --game <jeu> --transitions N` : collecte sur plusieurs processus (un par cœur, moins un), avec une barre de progression.
- Graine de chaque épisode dérivée d'une graine globale, donc collecte reproductible.
- Mesure du débit en transitions par seconde, affichée à la fin.
- **Vérification :**
  - Claude : petite collecte en test.
  - Mohamed, sur le MSI : collecte complète d'un million de transitions par jeu, en quelques minutes d'après les estimations (à mesurer).

### 1.10 Dataset

- `data/dataset.py` : construit le cache `memmap` à partir des `.npz` (D-008), puis fournit des échantillons PyTorch : 4 images et 4 actions de contexte → image suivante, récompense, fin.
- Début d'épisode : le contexte manquant est complété en répétant la première image avec l'action « rien » (voir question B).
- Statistiques des événements rares par jeu (pommes, morts, briques, victoires), et distribution des longueurs de serpent pour vérifier D-012.
- **Vérification :** test des formes, et alignement image/action/récompense vérifié à la main sur un épisode court.

## Volumes attendus

| | Snake | Breakout |
|---|---|---|
| Transitions | 1 M | 1 M |
| `.npz` compressés | ~1 Go (estimation : images très simples) | ~1 Go |
| Cache `memmap` | ~12 Go | ~12 Go |

Le MSI a 257 Go libres : aucun problème. **Le Mac (11 Go libres) ne doit faire que de petites collectes de test.**

## Questions à valider avec le plan

- **A. Breakout limité à 1 000 pas ?** Le cahier des charges ne fixe une limite que pour Snake. Sans limite, une balle qui rebondit en boucle sans toucher de brique ferait une partie infinie. **Proposition :** même limite de 1 000 pas, en `truncated`.
- **B. Début d'épisode dans le dataset ?** Les 4 premières transitions de chaque épisode n'ont pas 4 images de contexte. **Proposition :** répéter la première image, comme DIAMOND. On garde ainsi les morts précoces, très nombreuses chez Snake avec la politique aléatoire. L'alternative, ignorer ces transitions, perdrait une bonne part des morts.
- **C. Tests automatiques sur GitHub (CI) ?** Une GitHub Action lance `ruff` et `pytest` sur CPU à chaque push, en 1 à 2 minutes. Hors cahier des charges, mais peu coûteux. **Proposition :** oui.
