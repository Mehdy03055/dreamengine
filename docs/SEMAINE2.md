# Semaine 2 : plan détaillé

> **Statut : validé par Mohamed le 02/10/2026** (questions A à D : propositions retenues, voir D-025 à D-028).
> **Terminée le 04/10/2026** : les deux world models sont cohérents sur 200 pas, `dream play` est validé sur le MSI ; bilans chiffrés en fin de `DECISIONS.md` (D-033 à D-035 ajoutées en cours de semaine).
> Découle de [`PLAN.md`](PLAN.md) (étapes 2.x), du cahier des charges (§6.3 à §6.5) et des décisions D-001 à D-024 de [`DECISIONS.md`](DECISIONS.md).

**Critère d'acceptation (cahier des charges, §7) :** Snake jouable dans le navigateur à 15 images/s ou plus, cohérent sur 200 pas.
**Point de contrôle :** si ce n'est pas atteint, on prolonge d'une semaine au lieu de passer à l'agent.

Livrables : world model de diffusion, modèle récompense/fin, métriques de dérive, `dream play`. Le world model de Breakout est entraîné aussi cette semaine, parce que la semaine 3 en a besoin.

## Le principe, en une image

```
4 dernières images + 4 dernières actions ──▶ U-Net de diffusion (EDM, 3 pas d'Euler) ──▶ image suivante
                                        └──▶ CNN + LSTM récompense/fin ──▶ +1 / 0 / −1, fin de partie ?
```

Le world model ne « calcule » pas le jeu : il part d'une image de bruit et la débruite en 3 passes, guidé par les images précédentes et l'action. Répété en boucle, ce mécanisme produit le rêve.

## Qui fait quoi

- **Claude** écrit le code, les tests et `DECISIONS.md`, et vérifie chaque étape sur CPU avec de très petits modèles : un commit par étape.
- **Mohamed** lance sur le MSI ce qui demande le GPU : un entraînement d'essai de 30 minutes, puis un entraînement d'une nuit par jeu. Il joue ensuite au rêve dans le navigateur. Chaque fois, une seule commande.

**Précaution pour les nuits d'entraînement :** PC branché, mise en veille désactivée dans Windows (sinon l'entraînement s'arrête), mode performance activé. L'entraînement reprend où il s'était arrêté s'il est interrompu (étape 2.4).

## Les étapes

### 2.1 Lecture de DIAMOND et vérification de sa licence

- Lecture du code du dénoiseur, de l'échantillonneur et du modèle récompense/fin de DIAMOND (`eloialonso/diamond`), et vérification de sa licence (D-013). Rien n'est copié en bloc.
- **Vérification :** une note dans `DECISIONS.md` : licence constatée, valeurs reprises comme point de départ et pourquoi.

### 2.2 U-Net (`world_model/unet.py`)

- U-Net 2D de la même forme que celui du banc d'essai de la semaine 0 : 4 niveaux de 64 canaux, 2 blocs résiduels par niveau, environ 4 M de paramètres.
- **Entrée :** les 4 images de contexte et l'image bruitée, concaténées sur les canaux (15 canaux).
- **Conditionnement par normalisation adaptative** (comme DIAMOND) : un vecteur qui combine les 4 actions (embeddings), le niveau de bruit de l'image à débruiter et le niveau de bruit ajouté au contexte (voir 2.3).
- Le nombre d'actions vient du jeu : rien à modifier pour un nouveau jeu.
- **Vérification :** tests des formes, du nombre de paramètres et du fait que la sortie dépend bien des actions et du contexte.

### 2.3 Diffusion EDM (`world_model/diffusion.py`)

- **Préconditionnement EDM** (Karras et al., 2022) :

  | Terme | Formule |
  |---|---|
  | `c_skip` | σ_d² / (σ² + σ_d²) |
  | `c_out` | σ · σ_d / √(σ² + σ_d²) |
  | `c_in` | 1 / √(σ² + σ_d²) |
  | `c_noise` | ln(σ) / 4 |

  Images ramenées dans [−1, 1], σ_d = 0,5.
- **Perte :** niveaux de bruit tirés selon une loi log-normale, perte pondérée comme dans EDM.
- **Échantillonneur d'Euler :** 3 pas par défaut, configurable. Calendrier de Karras (σ_max = 5, σ_min = 0,002, ρ = 7).
- **Augmentation par bruit du contexte** (parade principale contre la dérive, §6.3) :
  - à l'entraînement, du bruit d'un niveau tiré au hasard est ajouté aux 4 images de contexte, et ce niveau est donné au réseau ;
  - le réseau apprend ainsi à corriger un contexte imparfait, exactement ce qu'il recevra en rêvant à partir de ses propres images ;
  - le niveau de bruit utilisé en rêve est choisi à l'étape 2.7, sur la courbe de dérive (voir question C).
- **Vérification :** tests unitaires :
  - les formules de préconditionnement ;
  - le calendrier décroissant qui finit à 0 ;
  - avec un dénoiseur « parfait » qui connaît la réponse, l'échantillonneur rend exactement l'image cible.

### 2.4 Entraînement du world model (`world_model/train.py`, `dream train`)

- AdamW (lr 1e-4), bf16, `torch.compile` sur CUDA (D-003), batch 64 (D-004), écrêtage des gradients.
- **Moyenne glissante des poids (EMA)**, utilisée pour échantillonner (voir question D).
- **Checkpoints réguliers et reprise exacte** après une interruption : poids, optimiseur, EMA, numéro de pas.
- **TensorBoard :**
  - pertes d'entraînement et de validation ;
  - erreur à 1 pas ;
  - vidéos de rollouts sur des épisodes de validation tous les N pas (§6.3).
- Durée réglable en pas ou en heures : `dream train --game snake --hours 8`.
- **Vérification :**
  - un test vérifie que la perte baisse nettement en surapprenant un petit lot de données ;
  - un test vérifie que la reprise après interruption donne le même état qu'un entraînement sans interruption.

### 2.5 Modèle récompense/fin (`world_model/reward_end.py`)

- CNN + LSTM (§6.3). À chaque pas, il reçoit l'image courante, l'action et l'image suivante, et prédit la récompense (3 classes) et la fin de partie (oui ou non).
- Entraîné sur des **séquences** de 16 pas tirées des épisodes, avec quelques pas de « mise en route » de la mémoire du LSTM.
- **Sur-échantillonnage des séquences qui contiennent un événement rare** (pomme, mort, brique, victoire), comme le demande §6.3. Sans ça, le modèle apprendrait à toujours répondre « 0, pas de fin », ce qui est juste 94 % du temps et inutile.
- Entraîné dans la même commande `dream train`, après le world model : environ 1 h.
- **Métrique :** F1 par classe rare sur la validation (§6.4).
- **Vérification :** tests des formes, de la remise à zéro de la mémoire entre épisodes et du sur-échantillonnage (part des séquences rares dans un lot).

### 2.6 Rêve interactif (`world_model/dream.py`)

- Un environnement « rêve » avec la même interface que le vrai jeu : `reset` part des 4 premières images d'un vrai épisode, et `step(action)` génère l'image suivante, la récompense et la fin prédites.
- Il fonctionne par lots : plusieurs rêves en parallèle sur le GPU. C'est ce qu'utiliseront l'évaluation de la dérive (2.7), `dream play` (2.9) et l'agent de la semaine 3.
- **Vérification :** tests avec des modèles factices : le contexte glisse correctement, la mémoire du LSTM suit les pas, plusieurs rêves en parallèle restent indépendants.

### 2.7 Mesure de la dérive (`eval/drift.py`)

- **Erreur à 1 pas** (MSE, SSIM) sur la validation (§6.4).
- **Rollouts de 50, 100 et 200 pas** qui rejouent les actions de vrais épisodes de validation, et courbe de l'erreur en fonction de l'horizon (§6.4).
- **Mesures de cohérence qui n'ont pas besoin du vrai jeu** (voir question A) :
  - écart des pixels à la palette du jeu (un rêve flou ou « baveux » s'écarte de la palette) ;
  - validité de la structure, lue sur l'image : un serpent avec une tête, un corps d'un seul tenant et une pomme ; une raquette, une balle et des briques à leur place.

  La lecture de structure est fournie par chaque jeu, dans son fichier, ce qui respecte la règle « un jeu = un fichier + un YAML ».
- Choix du niveau de bruit de contexte utilisé en rêve : celui qui donne la meilleure courbe de dérive.
- Rapport `runs/<jeu>/world_model/drift.md` avec les courbes et une planche d'images.
- **Vérification :** tests :
  - sur de vraies images, l'écart à la palette est nul et la structure toujours valide ;
  - sur des images dégradées exprès (flou, bruit, tête effacée), les mesures montent.

### 2.8 Entraînement de Snake sur le MSI

- **D'abord un essai de 30 minutes :** on vérifie que la perte baisse et que les premières vidéos ressemblent à quelque chose. Ça évite de perdre une nuit sur un bug.
- **Puis l'entraînement d'une nuit**, et le rapport de dérive.
- Si la cohérence à 200 pas n'est pas atteinte, les trois signaux de décision ci-dessous disent quoi faire.

### 2.9 `dream play` (`play/server.py`, `play/static/index.html`)

- Serveur FastAPI local avec WebSocket (§6.5). Le navigateur envoie la touche courante, et le serveur renvoie l'image générée en PNG.
- Page HTML unique, sans framework :
  - image agrandie ×8 en pixel art ;
  - score cumulé prédit par le modèle ;
  - images/s ;
  - bouton de réinitialisation ;
  - pause au départ, comme en mode humain.
- Contexte initial : les 4 premières images d'un vrai épisode tiré au hasard (§6.5).
- **Mesure des images/s en conditions de jeu**, affichée et consignée.
- **Vérification :** test du serveur avec un client WebSocket et des modèles factices. Puis Mohamed joue sur le MSI, et on enregistre un GIF.

### 2.10 Entraînement de Breakout sur le MSI

- Une nuit d'entraînement, puis le rapport de dérive. Breakout n'entre pas dans le critère d'acceptation de la semaine 2, mais son world model est nécessaire en semaine 3.

## Budget de calcul

| Tâche | Durée estimée sur le MSI |
|---|---|
| Construction du cache (une fois par jeu) | ~3 min |
| Essai du world model | 30 min |
| World model, une nuit | ~100 000 pas, 4 à 8 h (D-005 : 3,7 h mesurées, marge de 2) |
| Modèle récompense/fin | ~1 h |
| Rapport de dérive | ~10 min |

Le cache pèse environ 12 Go par jeu (D-008) : 24 Go pour les deux, sur 257 Go libres.

## Les trois signaux qui décident d'ajouter des données

Collecter un million de transitions de plus prend 20 secondes (bilan de la semaine 1). On n'en ajoute donc que sur une mesure, jamais par principe :

| Signal mesuré | Diagnostic | Remède |
|---|---|---|
| Perte de validation nettement au-dessus de la perte d'entraînement | Le modèle apprend par cœur | Plus de données, même mélange |
| Cohérence qui se dégrade surtout quand le serpent est long | Trop peu de longues parties (584 épisodes heuristiques) | Plus d'épisodes heuristiques seulement |
| F1 faible sur pommes, morts ou briques | Événements rares trop peu vus | Plus de sur-échantillonnage, puis plus de données |

Si la dérive vient du modèle lui-même et non des données, les parades sont, dans l'ordre : plus de bruit de contexte, plus de pas d'Euler, un U-Net plus large (PLAN, « Risques suivis »).

## Questions à valider avec le plan

- **A. Comment mesurer la « cohérence sur 200 pas » ?**
  Le cahier des charges demande une erreur à 200 pas sous un seuil justifié. Mais comparer pixel par pixel le rêve et le vrai jeu ne marche pas pour Snake : la nouvelle pomme apparaît à un endroit **aléatoire**. Dès la première pomme mangée, le rêve et la réalité divergent légitimement, même avec un world model parfait. Et en jeu interactif, il n'y a de toute façon pas de vrai jeu en face.
  **Proposition :**
  - garder la comparaison au vrai jeu, demandée au §6.4, mais la mesurer jusqu'à la première pomme mangée, là où le jeu est entièrement déterminé par les actions ;
  - juger la cohérence sur 200 pas avec les mesures sans référence de l'étape 2.7.

  **Seuil proposé :** au moins 90 % d'images structurellement valides au pas 200, sur 50 rollouts, et un écart à la palette au pas 200 au plus double de celui du pas 1. On y ajoute l'inspection visuelle des vidéos, comme le prévoit le cahier des charges.
- **B. « 15 images/s » et vitesse de jeu de Snake.**
  Le cahier des charges demande au moins 15 images/s et une touche envoyée 15 à 20 fois par seconde. Or Snake à 15 pas par seconde est injouable : c'était ton retour en mode humain, à 10 pas/s déjà.
  **Proposition :** les 15 images/s sont une **capacité mesurée** (le serveur sait générer au moins 15 images par seconde), et la cadence de jeu est réglable par jeu. Snake à 7 pas/s comme en mode humain, Breakout à 15 pas/s.
- **C. Bruit de contexte en rêve.**
  **Proposition :** comparer 3 niveaux (aucun, faible, moyen) sur la courbe de dérive et garder le meilleur. C'est le réglage qui pèse le plus sur la dérive, et il ne coûte qu'une mesure, pas un nouvel entraînement.
- **D. Moyenne glissante des poids (EMA).**
  C'est une pratique standard en diffusion : les images générées sont plus stables, et ça ne coûte presque rien. Elle n'est pas dans le cahier des charges.
  **Proposition :** oui.
