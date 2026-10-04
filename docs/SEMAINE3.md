# Semaine 3 : plan détaillé

> **Statut : validé par Mohamed le 04/10/2026** (réponses aux questions A à C : D-036 à D-038).
> Découle de [`PLAN.md`](PLAN.md) (étapes 3.1 à 3.8), du cahier des charges (§6.6, §6.7) et des décisions D-001 à D-035 de [`DECISIONS.md`](DECISIONS.md).

**Critère d'acceptation (cahier des charges, §7) :** l'agent entraîné uniquement dans le rêve bat la politique aléatoire dans le vrai jeu, sur les 2 jeux (100 parties, intervalles de confiance à 95 % disjoints).

Livrables : `dream agent` (entraînement dans le rêve) et `dream eval` (évaluation dans le vrai jeu, rapport `runs/<jeu>/report.md`).

## Le principe

```
contexte réel tiré des données ──▶ 15 pas dans le rêve (l'agent choisit, le rêve répond) ──▶ points prédits
                                                    │
                     l'agent renforce les choix qui ont mené à des points ◀┘
```

L'agent ne voit que des images, comme un joueur. À chaque pas, il choisit une touche ; le rêve (world model + modèle récompense/fin, réglages de `dream.json`) génère l'image suivante et dit si un point est marqué ou si la partie est finie. L'agent apprend ainsi des milliers de petites parties imaginées, **sans jamais toucher au vrai jeu**. On ne le confronte au vrai jeu qu'après, avec `dream eval`.

## Qui fait quoi

- **Claude** écrit le code et les tests, les vérifie sur CPU avec de petits modèles : un commit par étape.
- **Mohamed** lance sur le MSI un essai de 30 minutes, puis une nuit d'entraînement par jeu, puis `dream eval`.

## Les étapes

### 3.1 L'agent : acteur-critique (`agent/actor_critic.py`)

- Architecture de DIAMOND (§6.6) :
  - un encodeur convolutif (32, 32, 64, 64 canaux, une réduction de moitié par niveau) qui lit l'image courante ;
  - une mémoire LSTM de 512 ;
  - deux têtes :
    - **l'acteur** donne une probabilité pour chaque touche ;
    - **le critique** estime combien de points l'agent peut encore espérer.
- Les deux têtes sont initialisées à zéro, comme dans DIAMOND : l'agent commence par jouer au hasard, avec des chances égales pour chaque touche.
- Le nombre de touches vient du jeu, donc aucun code n'est propre à Snake ou à Breakout.
- **Vérification :**
  - tests des formes ;
  - politique uniforme au départ ;
  - la mémoire repart de zéro entre deux parties ;
  - dérouler pas à pas donne la même chose que d'un coup.

### 3.2 L'imagination (`agent/imagination.py`)

- **Départ :** un lot de 32 contextes réels tirés **des données d'entraînement**, 4 images et les 3 touches qui les séparent. On fait passer ces 4 images dans la mémoire de l'agent pour la mettre en route.
- **Déroulé :** 15 pas dans le rêve (H = 15, §6.6), avec les rêves en parallèle sur le GPU (`DreamEnv` de la semaine 2, passes adaptatives comprises). À chaque pas, l'agent choisit, et le rêve renvoie image, point et fin prédits.
- **Fin de partie :** une partie finie dans le rêve est masquée pour les pas restants.
- **Vérification :** tests avec de petits modèles :
  - trajectoires de 15 pas ;
  - masque correct après une fin ;
  - contextes tirés seulement des données d'entraînement.

### 3.3 L'apprentissage (`agent/train.py`, `dream agent`)

- **REINFORCE avec baseline de valeur et λ-returns** (§6.6), valeurs de DIAMOND : λ = 0,95, γ = 0,985, bonus d'entropie 0,001 (porté à 0,01 après le premier essai, D-043), AdamW (lr 1e-4), écrêtage des gradients à 100.
  - Le **λ-return** est la somme des points obtenus pendant les 15 pas, complétée par l'estimation du critique pour la suite.
  - L'acteur renforce les touches qui ont fait **mieux que prévu** par le critique.
  - Le critique apprend à mieux prévoir.
  - Le bonus d'entropie empêche l'agent de se figer trop tôt sur une seule stratégie.
- Points prédits ramenés à −1, 0 ou +1 (comme DIAMOND).
- Même robustesse qu'en semaine 2 :
  - checkpoints toutes les 1 000 mises à jour, et **reprise exacte** après une interruption ;
  - arrêt sur un nombre de mises à jour ou sur une durée (`--hours`) ;
  - TensorBoard : points imaginés par trajectoire, entropie, pertes.
- Les checkpoints intermédiaires sont **gardés** (un tous les 2 500 pas) : `dream eval` pourra tracer après coup la courbe d'apprentissage **dans le vrai jeu**, sans que l'entraînement y ait jamais touché.
- **Vérification :**
  - λ-returns comparés à un calcul fait à la main ;
  - sur un « rêve » factice où une touche rapporte toujours un point, l'agent apprend à la choisir ;
  - reprise exacte.

### 3.4 Le test « rêve pur » (§6.6)

- Un test lance `dream agent` sur de petits modèles en faisant échouer **tout appel au vrai jeu** (`reset` et `step` de tous les jeux enregistrés).
- S'il passe, c'est la preuve automatique que l'agent n'a jamais vu le vrai jeu pendant son apprentissage.
- **Vérification :** le test passe, et un test de contrôle vérifie qu'il échouerait bien si le vrai jeu était appelé.

### 3.5 L'évaluation dans le vrai jeu (`eval/real_env_eval.py`, `dream eval`)

- **100 parties à graines fixes**, différentes de celles de la collecte, identiques pour toutes les politiques (§6.7).
- **Trois politiques comparées :** aléatoire, heuristique (« scriptée »), agent du rêve.
- **Résultats pour chacune :** moyenne, écart-type, intervalle de confiance à 95 % par bootstrap (10 000 rééchantillonnages, graine fixe).
- **Écart rêve / réalité**, la question de recherche du projet : le même agent joue aussi 100 parties **dans le rêve**, depuis de vrais départs, et on compare son score rêvé à son score réel.
- **Courbe d'apprentissage réelle :** chaque checkpoint gardé est évalué sur 20 parties.
- **Vérification :**
  - bootstrap déterministe à graine fixée ;
  - intervalles corrects sur des données connues ;
  - la politique aléatoire retrouve les scores de la semaine 1.

### 3.6 Le rapport (`eval/report.py`)

- `runs/<jeu>/report.md`, généré automatiquement (§6.7) :
  - tableau des trois politiques et verdict du critère (« intervalles disjoints : oui ou non ») ;
  - graphique des scores avec leurs intervalles ;
  - courbe d'apprentissage réelle ;
  - score rêvé contre score réel ;
  - GIF d'une partie réelle de l'agent.
- L'analyse des « exploits du rêve » (§6.7) est prévue en semaine 4 (PLAN, 4.1). Le rapport en prépare le terrain avec l'écart rêve / réalité.

### 3.7 Snake sur le MSI

- **Essai de 30 minutes :** les points imaginés doivent augmenter, et on mesure la vitesse en mises à jour par seconde.
- Une nuit d'entraînement, puis `dream eval`.

### 3.8 Breakout sur le MSI

- Une nuit d'entraînement, puis `dream eval`.

## Budget de calcul (à confirmer par l'essai de 30 minutes)

| Tâche | Estimation |
|---|---|
| Une mise à jour | 32 trajectoires × 15 pas = 480 images rêvées, avec 3 passes en lot, plus quelques images refaites après un événement : de l'ordre d'une seconde |
| Une nuit (~7 h) | ~25 000 mises à jour, soit ~12 millions d'images rêvées |
| `dream eval` | 300 parties réelles + 100 parties rêvées + la courbe : de l'ordre de 10 à 20 minutes |

Si l'essai montre moins de 0,5 mise à jour par seconde, on réduit le lot à 16 trajectoires ou on raccourcit l'évaluation des checkpoints. Ce point sera signalé tôt.

## Si l'agent ne bat pas le hasard

Le risque est faible sur ce critère : la politique aléatoire marque en moyenne −0,9 sur Snake et 0,2 sur Breakout. Si c'est le cas, on diagnostiquera dans l'ordre (PLAN) :

1. le modèle récompense/fin : il est déjà excellent (F1 de 0,97 à 1,0) ;
2. la dérive à 15 pas : déjà mesurée et faible ;
3. l'entropie et le taux d'apprentissage ;
4. la collecte itérative, en dernier recours.

Le risque plus intéressant est l'inverse : **un agent excellent dans le rêve et moyen dans le vrai jeu**. Ce n'est pas un échec, c'est précisément la question de recherche, et le rapport le mesurera.

## Questions à valider avec le plan

- **A. L'agent joue-t-il en tirant au sort selon ses probabilités, ou toujours sa touche préférée ?**
  - **Proposition :** tirer au sort, comme pendant l'apprentissage. Jouer toujours la touche préférée peut faire tourner l'agent en boucle, par exemple un serpent qui tourne en rond.
  - On le garde pour l'évaluation officielle, et on donne le score « touche préférée » à titre indicatif dans le rapport.
- **B. Référence optionnelle (§6.7) : le même agent entraîné dans le vrai jeu.**
  - **Proposition :** pas en semaine 3. Elle demande d'écrire une boucle d'apprentissage dans le vrai jeu et une nuit de calcul par jeu.
  - On la garde pour la semaine 4 si le temps le permet. Elle donnerait un point de comparaison précieux pour la question de recherche.
- **C. Durée d'apprentissage : une nuit par jeu.**
  - **Proposition :** environ 25 000 mises à jour, à ajuster après l'essai de 30 minutes. La courbe d'apprentissage réelle dira si c'était assez.
