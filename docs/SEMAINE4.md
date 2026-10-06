# Semaine 4 : plan détaillé

> **Statut : validé par Mohamed le 06/10/2026** (réponses aux questions A à D : D-046 à D-049).
> Découle de [`PLAN.md`](PLAN.md) (étapes 4.1 à 4.6), du cahier des charges (§6.5, §6.7, §7) et des bilans de la semaine 3 dans [`DECISIONS.md`](DECISIONS.md).

**Critère d'acceptation (cahier des charges, §7) :** une personne extérieure installe le projet et lance `dream play` en moins de 10 minutes en suivant le README.

Livrables (§7) : analyse des échecs (« exploits du rêve »), mode `dream compare`, README avec GIF, rapport technique `docs/REPORT.md`, nettoyage, test d'installation sur une machine propre.

## Le point dur : `dream play` en 10 minutes sans entraîner

Aujourd'hui, `dream play` demande un world model entraîné, donc une nuit de calcul, et les données de collecte pour choisir le départ. Une personne extérieure n'a ni l'un ni l'autre. Deux changements sont donc indispensables :

- **des poids pré-entraînés téléchargeables** : le world model (poids EMA seulement), le modèle récompense/fin, les réglages du rêve (`dream.json`) et l'agent, soit quelques dizaines de Mo par jeu ;
- **un départ sans données** : la partie rêvée commence sur la première image d'une vraie partie (le jeu lui-même la fournit), répétée comme en début d'épisode (D-015), comme pour le score rêvé de `dream eval` (D-041).

Vitesse sans carte graphique, mesurée sur un processeur à 4 cœurs : environ 6 images/s, contre 40 sur le MSI. C'est jouable mais lent ; le README recommandera une carte NVIDIA et dira à quoi s'attendre sans.

## Qui fait quoi

- **Claude** écrit le code et les tests (un commit par étape), le rapport et le README.
- **Mohamed** lance sur le MSI les analyses et les GIF (quelques minutes chacun), publie les poids, puis chronomètre l'installation sur une machine propre.

## Les étapes

### 4.1 Les poids pré-entraînés (`dream export`, `dream download`)

- `dream export --game <jeu>` rassemble dans `dist/<jeu>/` uniquement ce qu'il faut pour jouer et évaluer : poids EMA du world model, modèle récompense/fin, `dream.json`, meilleur agent. Pas d'optimiseur ni de données.
- `dream download --game <jeu>` télécharge ces fichiers à l'endroit attendu (`runs/<jeu>/`) et vérifie leur empreinte SHA-256.
- `dream play` démarre sans données de collecte (départ sur la première image d'une vraie partie).
- **Vérification :** tests avec de petits modèles (export puis rechargement, empreinte fausse refusée, `dream play` sans dossier `data/`).

### 4.2 Le moteur de comparaison rêve / vrai jeu

- Un même moteur fait avancer côte à côte le rêve et le vrai jeu, à partir de la même première image et avec les mêmes touches. Les touches viennent d'un humain ou de l'agent.
- Il note, pas à pas, les points et fins de partie de chacun, et repère le **point de divergence légitime** : dans Snake, la première pomme mangée (la suivante tombe au hasard, D-025) ; dans Breakout, aucun, car le jeu ne tire au hasard qu'au départ.
- **Vérification :** tests sur le jeu factice et sur de petits modèles (mêmes touches des deux côtés, divergence au bon pas).

### 4.3 Les exploits du rêve (§6.7)

Deux mesures complémentaires, sur les parties de l'agent :

- **Avant la divergence** (moteur 4.2, l'agent jouant dans le rêve) : chaque point accordé par le rêve mais pas par le vrai jeu au même pas est un **exploit**. Chaque point du vrai jeu oublié par le rêve est un **point manqué**. On les compte, on enregistre un GIF rêve | vrai jeu de chaque cas (les 10 premiers), et on regarde ce qui se passe à l'écran.
- **Pas à pas, sur les vraies parties de l'agent** : à chaque pas, le rêve prédit le point et la fin à partir des 4 vraies images. On compte les fausses alertes et les oublis là où l'agent joue réellement, ce qui distingue l'erreur de prédiction pure de la dérive du rêve.
- Résultat attendu : expliquer pourquoi le rêve surestime l'agent de Snake (+14,5 contre +10,1, écart-type 24) et sous-estime celui de Breakout (+16,5 contre +18,9).
- `dream eval` ajoute une section « Exploits du rêve » au rapport de chaque jeu.
- **Vérification :** tests avec un faux rêve qui invente un point à un pas connu (détecté au bon pas, GIF écrit).

### 4.4 `dream compare` (§6.5)

- **Dans le navigateur :** la page de `dream play` montre les deux images côte à côte, rêve à gauche, vrai jeu à droite, avec les deux scores. Un humain joue au clavier, ou `--agent` fait jouer l'agent.
- **En GIF :** `dream compare --game <jeu> --agent --gif demo.gif` enregistre une partie sans navigateur. Ce GIF est la démo principale du README.
- **Vérification :** test du serveur (les deux images reçues à chaque pas) et du GIF.

### 4.5 Le choix de la politique dans le rêve (amélioration bon marché)

- Dans les deux jeux, l'agent qui joue toujours sa touche préférée bat le tirage au sort (Snake +14,1 contre +10,1 ; Breakout +26,3 contre +18,9).
- Comme pour la mémoire (D-044), `dream eval` choisirait **dans le rêve** entre tirage et touche préférée, puis mesurerait la politique retenue dans le vrai jeu. Le score officiel de D-036 reste affiché, pour la comparaison.
- Pas de réentraînement : une réévaluation par jeu (environ 30 minutes).

### 4.6 Le rapport technique `docs/REPORT.md`

- Réponse à la question de recherche : l'écart entre rêve et réalité, chiffré sur les deux jeux, et ses causes (dérive, récompenses mal prédites, exploits), avec les mesures de 4.3.
- Le parcours honnête de la semaine 3 : agent figé, critique qui s'emballe, et les corrections qui ont mené de −0,1 à +10 pommes par partie (D-042 à D-045).
- Les apports propres au projet : passes adaptatives (D-034) et mesure du hasard (D-035).
- Section « Perspectives » : les 7 pistes discutées le 03/10/2026.

### 4.7 README et finition

- Démarrage rapide en 4 commandes : cloner, `uv sync`, `dream download`, `dream play`.
- GIF : la démo `dream compare`, et les vrais jeux joués par l'agent.
- Tableau des résultats, matériel conseillé, vitesse attendue sans carte graphique.
- `--help` relu sur chaque commande ; nettoyage du code et des documents ; CI verte.

### 4.8 Test d'installation sur une machine propre (critère)

- Sur une machine qui n'a jamais vu le projet, la personne suit le README à la lettre, chronomètre, et note chaque blocage.
- Je fais d'abord le même test de mon côté, dans un environnement vierge, sans carte graphique, pour corriger les blocages évidents avant le vrai test.
- **Critère :** `dream play` ouvert dans le navigateur en moins de 10 minutes.

### 4.9 Bonus, seulement s'il reste du temps

- **Horizon de 30 pas pour Breakout :** le plateau vient probablement de l'horizon de 15 pas, plus court qu'un aller-retour de la balle. Une nuit d'apprentissage, puis `dream eval`.
- **Habillage décoratif :** un rendu plus joli à l'affichage seulement, dans `dream human` et `dream play`, sans toucher aux images 64x64 du world model (promis lors de D-021).
- La collecte itérative (§6.6, bonus) est écartée : elle demanderait de réentraîner les world models, plusieurs nuits.

## Ordre et budget

| Ordre | Étapes | Temps machine sur le MSI |
|---|---|---|
| 1 | 4.1, 4.2, 4.3 | analyse des exploits : environ 20 minutes par jeu |
| 2 | 4.4, 4.5 | GIF : quelques minutes ; réévaluation : 30 minutes par jeu |
| 3 | 4.6, 4.7 | aucun |
| 4 | 4.8 | 10 minutes, chronométrées |
| 5 | 4.9 | une nuit pour Breakout |

Les étapes 1 à 4 couvrent tous les livrables du cahier des charges ; 4.9 ne commence qu'une fois le critère atteint.

## Questions à valider avec le plan

- **A. Où héberger les poids, et le dépôt devient-il public ?**
  - Une personne extérieure ne peut ni cloner ni télécharger quoi que ce soit dans un dépôt privé.
  - **Proposition :** rendre le dépôt public à la fin de la semaine (la licence MIT est déjà choisie, D-013) et publier les poids comme fichiers d'une « release » GitHub, gratuite et sans compte supplémentaire.
  - Autre possibilité : Hugging Face, l'hébergeur habituel des modèles, qui demande un compte de plus.
- **B. Qui fait le test d'installation ?**
  - **Proposition :** une autre personne sur son propre ordinateur, si possible, puisque le critère parle d'une personne extérieure.
  - À défaut, toi sur une nouvelle distribution WSL vierge, en suivant le README sans rien sauter.
- **C. Les améliorations de l'agent (4.5 et 4.9) : oui ?**
  - **Proposition :** 4.5 oui, car elle est bon marché et honnête (choix fait dans le rêve). L'horizon de 30 pas pour Breakout seulement si le temps le permet, après le critère.
- **D. L'habillage décoratif : on le garde ?**
  - **Proposition :** en bonus seulement, après le critère. Le pixel art actuel est lisible et honnête ; l'habillage est cosmétique.
