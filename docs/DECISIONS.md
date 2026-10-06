# DreamEngine : journal des décisions

Chaque décision de conception non triviale, en 2 ou 3 phrases : quoi, pourquoi, alternatives écartées (cahier des charges, §0).

---

## Semaine 0 : état des lieux (02/10/2026)

### Inventaire de la machine cible

| Élément | Valeur relevée |
|---|---|
| PC | MSI Cyborg 15 A13VF |
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8 Go de VRAM, bf16 pris en charge |
| Pilote NVIDIA | 610.78 (Windows), CUDA 13.3 côté pilote |
| RAM | 15,7 Go, dont 10 Go attribués à WSL (+ 8 Go de swap) |
| Disque | 257 Go libres sur C: |
| Système | Windows 11, WSL2, Ubuntu 24.04.5 LTS, Python 3.12.3 |
| Logiciels | PyTorch 2.14.1 (CUDA 13.0), uv 0.12.22, git 2.43.0, gh 2.102.0 |
| Affichage | WSLg fonctionnel (fenêtre Pygame ouverte, pilote x11) |

### Banc d'essai (`scripts/semaine0/bench_gpu.py`)

U-Net de référence de 3,77 M de paramètres, de même forme et de même coût que le world model prévu (entrée 4 images de contexte + 1 image bruitée en 64x64, conditionnement par normalisation adaptative), en bf16.

| | Sans `torch.compile` | Avec `torch.compile` |
|---|---|---|
| Entraînement, batch 32 | 7,7 pas/s · 2,0 Go | 12,0 pas/s · 0,7 Go |
| Entraînement, batch 64 | 4,1 pas/s · 4,0 Go | 7,6 pas/s · 1,3 Go |
| Entraînement, batch 128 | 0,9 pas/s · 7,9 Go (saturation) | 3,7 pas/s · 2,6 Go |
| Entraînement, batch 256 | mémoire insuffisante | 1,9 pas/s · 5,1 Go |
| Inférence (batch 1, 3 pas d'Euler) | 32,5 images/s | 81,2 images/s |

### D-001 : WSL2 Ubuntu comme environnement de travail

Tout le projet (entraînement, collecte, `dream human`, `dream play`) tourne dans WSL2 Ubuntu 24.04. Le GPU y est visible, WSLg affiche les fenêtres Pygame et `torch.compile` y fonctionne, ce qui n'est pas le cas sous Windows natif. Le repli prévu par le plan (`dream human` en Python Windows natif) n'est pas nécessaire.

### D-002 : 10 Go de RAM pour WSL, pas 12

Le fichier `.wslconfig` existant attribue 10 Go à WSL sur 15,7 Go ; on le garde. Passer à 12 Go, comme le prévoyait le plan, ne laisserait que 3,7 Go à Windows, ce qui est juste avec un navigateur ouvert pour `dream play`. Les données d'entraînement seront lues via un cache `memmap` sur disque, pas chargées en RAM, donc 10 Go suffisent ; on ne réévaluera qu'en cas de manque constaté en semaine 2.

### D-003 : `torch.compile` activé par défaut sur CUDA

Sur le MSI, `torch.compile` double le débit d'entraînement (7,6 contre 4,1 pas/s au batch 64), divise la mémoire par 3 et porte l'inférence de 32 à 81 images/s. Il est donc activé par défaut sur CUDA, avec une option pour le désactiver et un repli automatique en mode normal sur MPS (Mac) et CPU. Prérequis : `build-essential` et `python3-dev` dans WSL (Triton compile du C au premier appel).

### D-004 : batch d'entraînement du world model fixé à 64 au départ

Le débit en images/s plafonne à environ 480 dès le batch 64 avec `torch.compile` : un batch plus grand n'accélère pas l'entraînement et réduit le nombre de mises à jour par époque. Le batch 64 n'occupe que 1,3 Go de VRAM, ce qui laisse de la marge pour grossir le U-Net si la qualité l'exige. Écarté : le batch 128 sans `torch.compile`, qui sature les 8 Go et fait chuter le débit à 0,9 pas/s.

### D-005 : verdict sur le budget de calcul des semaines 2 et 3

100 000 pas au batch 64 prennent environ 3,7 h, soit une nuit d'entraînement par jeu : la semaine 2 tient sur le MSI. Les 15 images/s de `dream play` sont atteints avec une marge de plus de 5 sur le U-Net seul, donc ce critère n'est plus un risque. Le banc d'essai ne mesure ni le chargement des données ni le modèle récompense/fin : on compte une marge de 2 sur les durées réelles.

### D-006 : commits signés avec l'adresse anonyme GitHub

Sur le MSI, `git config user.email` vaut `238254076+Mehdy03055@users.noreply.github.com`. Cette adresse est toujours rattachée au profil GitHub, contrairement à l'adresse relais Apple utilisée sur le Mac, et n'expose pas d'adresse personnelle dans l'historique si le dépôt devient public.

---

## Questions tranchées avant la semaine 1 (02/10/2026)

Propositions de `PLAN.md` (« Questions à trancher avant de coder ») validées par Mohamed.

### D-007 : un fichier `.npz` par épisode, même pour des dizaines de milliers d'épisodes

On garde le format imposé par le cahier des charges : un `.npz` compressé par épisode et un index JSON. Le système de fichiers ext4 de WSL gère sans difficulté plus de 50 000 fichiers ; la lenteur viendrait seulement de leur lecture pendant l'entraînement, ce que règle D-008. Écarté : regrouper les épisodes par lots, qui complique l'ajout d'épisodes (collecte itérative) sans gain réel.

### D-008 : entraînement sur un cache `memmap` dérivé des `.npz`

Les `.npz` restent la source de vérité ; une conversion unique produit un cache `memmap` non compressé (environ 12 Go par jeu pour 1 M d'images) que l'entraînement lit directement depuis le disque. On évite ainsi de tout charger en RAM (10 Go pour WSL) ou de décompresser à chaque échantillon. Écarté : chargement complet en RAM (impossible) et décompression à la volée (goulot sur le CPU).

### D-009 : Snake, « rien » continue tout droit et le demi-tour est ignoré

L'action « rien » conserve la direction courante, et un demi-tour direct est traité comme « rien ». Sinon, un demi-tour tuerait le serpent sans que l'image permette de le prévoir, ce qui injecterait du bruit dans le modèle récompense/fin. Écarté : la mort sur demi-tour (règle de certains Snake, mais imprévisible depuis l'image).

### D-010 : Breakout, au plus une brique cassée par pas

La physique résout au plus une collision avec une brique par pas, et la vitesse de la balle ne dépasse pas la hauteur d'une brique. La récompense reste ainsi une classe dans {−1, 0, +1}, comme l'impose le cahier des charges pour le modèle récompense/fin. Écarté : récompense égale au nombre de briques cassées, incompatible avec cette classification.

### D-011 : le modèle récompense/fin apprend `terminated`, jamais `truncated`

La fin apprise est la mort ou la victoire, visibles à l'image ; la limite de 1 000 pas (`truncated`) ne l'est pas, et l'apprendre reviendrait à apprendre du bruit. Pendant l'imagination, la longueur des trajectoires est fixée par l'horizon H, pas par une troncature prédite.

### D-012 : mélange des politiques de collecte compté en transitions

Les proportions 40 % aléatoire, 40 % heuristique et 20 % heuristique bruitée (ε = 0,3) portent sur le nombre de transitions, pas sur le nombre d'épisodes. Les épisodes aléatoires de Snake durent une dizaine de pas : comptés en épisodes, ils rempliraient le dataset de serpents courts en début de partie, et le world model dériverait sur les parties longues que mesure le critère des 200 pas.

### D-013 : licence MIT

Le dépôt est publié sous licence MIT, la plus simple et la plus répandue pour un projet de portfolio. Le code de DIAMOND (dépôt `eloialonso/diamond`) sert d'inspiration ; sa licence sera vérifiée avant toute reprise d'un extrait, et rien n'est copié en bloc (cahier des charges, §9).

---

## Semaine 1 : fondations, jeux, collecte

Plan détaillé validé par Mohamed le 02/10/2026 (`docs/SEMAINE1.md`), avec les réponses suivantes à ses questions A, B et C.

### D-014 : Breakout limité à 1 000 pas, comme Snake

Une partie de Breakout est tronquée (`truncated`) après 1 000 pas, comme Snake. Le cahier des charges ne fixe pas de limite pour Breakout, mais une balle qui rebondit en boucle sans toucher de brique produirait une partie infinie, qui bloquerait la collecte et l'évaluation.

### D-015 : début d'épisode complété en répétant la première image

Pour les 3 premières transitions d'un épisode, le contexte de 4 images est complété en répétant l'image initiale, avec l'action « rien » aux positions manquantes (choix de DIAMOND). On garde ainsi les morts précoces, très nombreuses chez Snake avec la politique aléatoire. Écarté : ignorer ces transitions, ce qui ferait perdre une grande partie des morts.

### D-016 : intégration continue sur GitHub

Une GitHub Action lance `ruff` et `pytest` sur CPU à chaque push. Hors cahier des charges, mais peu coûteuse ; elle détecte les régressions sans dépendre d'une machine en particulier.

### D-017 : chaque jeu porte ses paramètres, ses touches et son heuristique

Un jeu est une sous-classe de `DreamGame` (elle-même un `gymnasium.Env`) qui déclare, dans son propre fichier, son schéma de paramètres, le nom de ses actions, ses touches pour `dream human` et sa politique heuristique. Le registre découvre automatiquement les modules de `dreamengine/games/`. Ajouter un jeu revient donc à écrire un fichier de jeu et un YAML, sans toucher à la collecte, à la CLI ni au registre (cahier des charges, §2). Écarté : un dictionnaire d'heuristiques dans `collect.py`, qu'il faudrait modifier à chaque nouveau jeu.

### D-018 : une suite de conformité commune à tous les jeux

`tests/test_conformite.py` est paramétrée sur tous les jeux enregistrés : forme et type de l'observation, actions, déterminisme à seed fixée, diversité des départs selon la seed, récompenses dans {−1, 0, +1}, cohérence de `terminated` et `truncated`, refus d'un paramètre inconnu. Un nouveau jeu y est soumis automatiquement, sans écrire de test supplémentaire.

### D-019 : Snake, corps dessiné en dégradé de la tête vers la queue

Le corps passe du vert clair (près de la tête, elle-même jaune) au vert sombre (au bout de la queue). Sur une image en aplat, deux segments parallèles du corps se confondent et l'ordre du corps est illisible ; or c'est lui qui dit quelle case la queue libère au pas suivant. Avec le dégradé, le world model lit cet ordre sur une seule image. Écarté : des cases séparées par un liseré noir, qui cachent les liaisons entre segments.

### D-020 : mode humain plus lent, avec une pause au départ

Retour de Mohamed après les premières parties : le jeu va trop vite, et le serpent meurt avant qu'on ait le temps de réagir. Chaque partie attend désormais une première flèche avant de démarrer, et la cadence passe à 7 pas/s pour Snake et 12 pour Breakout. Ces réglages ne touchent que l'affichage en mode humain : le world model apprend pas par pas, sans notion de durée, et les données collectées sont identiques.

### D-021 : Snake, museau arrondi et pomme arrondie

Demande de Mohamed : un rendu plus soigné. Les coins avant de la tête et les quatre coins de la pomme sont laissés au fond : la tête prend la forme d'un museau qui pointe dans la direction du mouvement, et la pomme s'arrondit. La direction se lit ainsi sur une seule image, ce qui aide le world model, sans ajouter de couleur ni de texture. Écarté : des yeux sombres de 1 pixel, illisibles sur une case de 4x4. Plus généralement, tout ce qui est purement décoratif (effet d'écran rétro, cadre, bandeau soigné) sera appliqué à l'affichage seulement, en semaine 4, pour ne pas compliquer les images que le world model doit apprendre.

### D-022 : split train/val fixé par un hachage de l'identifiant d'épisode

Chaque épisode reçoit un identifiant `<session>-<processus>-<numéro>`, et son split est fixé par un hachage SHA-256 de cet identifiant (5 % en validation). Le split ne dépend ni de l'ordre ni du nombre d'épisodes : ajouter des épisodes plus tard (collecte itérative, §6.6) ne fait jamais passer un épisode existant de train à val. Écarté : un tirage aléatoire au moment de l'écriture de l'index, qu'il faudrait mémoriser et qui changerait si l'on reconstruit l'index.

### D-023 : collecte parallèle, chaque processus écrit ses propres épisodes

`dream record` lance un processus par cœur (moins un) avec le mode `spawn` (identique sous Linux, macOS et Windows). Chaque processus reçoit sa part des transitions, son propre générateur dérivé de la graine de la config et du numéro de session, et écrit lui-même ses `.npz` ; seul l'index est écrit par le processus principal, à la fin. On évite ainsi de faire transiter les images entre processus. Une même graine et un même nombre de processus redonnent exactement les mêmes épisodes. Mesuré dans un conteneur à 4 cœurs : 7 800 transitions/s pour Snake, 13 100 pour Breakout, et environ 100 à 140 Mo de `.npz` par million de transitions.

### D-024 : dataset paresseux sur le cache, statistiques lues sans les images

Le cache `memmap` est construit une fois à partir de l'index et reconstruit seulement si la liste des épisodes change (signature des identifiants) ; `meta.json` est écrit en dernier, donc un cache interrompu est refait. `TransitionDataset` n'ouvre le fichier d'images qu'à la première lecture, dans chaque processus du `DataLoader` : sinon, l'envoyer aux processus copierait toutes les images. Mesuré sur 100 000 transitions : 8 800 à 13 000 échantillons/s avec 3 processus, contre environ 480 consommés par l'entraînement (D-004). Les statistiques d'événements rares ne lisent que les récompenses dans les `.npz`, sans décompresser les images.

### Bilan de la semaine 1 : collecte complète sur le MSI (02/10/2026)

| | Snake | Breakout |
|---|---|---|
| Transitions / épisodes | 1 001 822 / 18 022 | 1 003 047 / 18 051 |
| Durée, débit | 18 s, 56 700 transitions/s | 11 s, 87 600 transitions/s |
| `.npz` sur disque | 105 Mo | 64 Mo |
| Mélange aléatoire / heuristique / bruité | 39,7 / 40,4 / 19,9 % | 39,6 / 40,5 / 19,9 % |
| Score moyen aléatoire / heuristique / bruité | −0,91 / 51,3 / 3,5 | 0,24 / 28,6 / 2,0 |
| Validation | 852 épisodes, 37 547 transitions | 858 épisodes, 39 371 transitions |
| Récompenses +1 / −1 | 4,5 % / 1,8 % | 2,0 % / 0 % |
| Score accumulé (médiane / 90 % / max) | 2 / 46 / 79 | 1 / 23 / 32 |

Critère d'acceptation de la semaine 1 atteint. Deux points à surveiller en semaine 2 :

- **Peu d'épisodes heuristiques.** 40 % des transitions viennent de 584 épisodes heuristiques pour Snake et de 415 pour Breakout, car ces épisodes sont longs (souvent tronqués à 1 000 pas). La diversité des situations avancées repose donc sur quelques centaines de parties ; si le world model dérive sur les longues parties, la première parade sera d'en collecter davantage (`dream record` ajoute des épisodes sans casser l'index).
- **Pas de classe −1 pour Breakout**, conformément au cahier des charges (+1 par brique, pas de pénalité à la perte de la balle). Le modèle récompense/fin n'aura que deux classes de récompense effectives pour ce jeu.

---

## Semaine 2 : world model, modèle récompense/fin, dérive, `dream play`

Plan détaillé validé par Mohamed le 02/10/2026 (`docs/SEMAINE2.md`), avec les réponses suivantes à ses questions A à D.

### D-025 : cohérence sur 200 pas jugée sans référence au vrai jeu

Dans Snake, la nouvelle pomme apparaît à un endroit aléatoire : dès la première pomme mangée, rêve et vrai jeu divergent légitimement, même avec un world model parfait, et en jeu interactif il n'y a pas de vrai jeu en face. La comparaison au vrai jeu (MSE, SSIM, §6.4) est donc mesurée jusqu'à la première récompense non nulle, là où le jeu est entièrement déterminé par les actions. La cohérence sur 200 pas est jugée par des mesures sans référence : écart des pixels à la palette du jeu et validité de la structure lue sur l'image. Seuil retenu : au moins 90 % d'images structurellement valides au pas 200 sur 50 rollouts, et un écart à la palette au pas 200 au plus double de celui du pas 1, plus l'inspection visuelle des vidéos.

### D-026 : « 15 images/s » est une capacité, la cadence de jeu est réglable

Le critère des 15 images/s porte sur la capacité de génération mesurée en conditions de jeu (batch 1, modèle récompense/fin compris). La cadence de jeu dans le navigateur est réglée par jeu : 7 pas/s pour Snake, comme en mode humain (D-020), et 15 pas/s pour Breakout, car Snake à 15 pas/s est injouable.

### D-027 : niveau de bruit de contexte en rêve choisi sur la courbe de dérive

Le world model est entraîné avec un bruit de contexte de niveau aléatoire, donné en conditionnement. En rêve, trois niveaux (aucun, faible, moyen) sont comparés sur la courbe de dérive et le meilleur est retenu ; ce choix ne demande pas de réentraînement.

### D-028 : moyenne glissante des poids (EMA) pour échantillonner

Une copie des poids moyennée au fil de l'entraînement (EMA) sert à générer les images : pratique standard en diffusion, elle stabilise la qualité des échantillons pour un coût négligeable. Hors cahier des charges, validée par Mohamed.

### D-029 : ce que l'on reprend de DIAMOND, et ce qui diffère

Lecture du dépôt `eloialonso/diamond` le 02/10/2026 : licence MIT constatée. Rien n'est copié ; les valeurs suivantes servent de point de départ, parce qu'elles ont fait leurs preuves sur Atari avec un U-Net de même taille.

- **Dénoiseur EDM :** σ_d = 0,5 ; bruit d'entraînement log-normal (moyenne −0,4, écart-type 1,2, borné à [0,002 ; 20]) ; « offset noise » de 0,3 (un décalage de couleur aléatoire par canal, qui aide à reproduire les grands aplats) ; sortie arrondie aux 256 niveaux d'un pixel ; dernière convolution initialisée à zéro.
- **Échantillonneur :** Euler, 3 pas, calendrier de Karras avec σ_max = 5, σ_min = 0,002, ρ = 7.
- **U-Net :** 4 niveaux de 64 canaux, 2 blocs par niveau, conditionnement de 256 dimensions, sans attention ; GroupNorm à groupes de 32 canaux ; bruit encodé par des « Fourier features ».
- **Optimisation :** AdamW, lr 1e-4, weight decay 1e-2, 100 pas de montée progressive du lr, écrêtage des gradients à 1.
- **Modèle récompense/fin :** encodeur convolutif (32 canaux) sur l'image courante et l'image suivante, conditionné par l'action, puis LSTM de 512 et deux têtes (3 classes de récompense, 2 classes de fin) ; séquences de H + 4 = 19 pas, mémoire du LSTM partant de zéro.

Différences voulues : **bruit sur les images de contexte** pendant l'entraînement, imposé par le cahier des charges (§6.3) et absent de la configuration Atari de DIAMOND, qui ne s'entraîne pas non plus sur ses propres prédictions (un seul pas autorégressif) ; batch de 64 au lieu de 32 (D-004) ; EMA des poids (D-028) ; jeu de données fixe plutôt que collecté au fil de l'entraînement.

### D-030 : entraînement reproductible et reprenable

Le lot et le bruit de chaque pas sont tirés de (graine, numéro du pas). Un entraînement interrompu (Ctrl-C, coupure, durée `--hours` écoulée) sauvegarde un checkpoint complet (poids, EMA, optimiseur, calendrier du lr), et relancer la même commande reprend exactement là où il s'était arrêté : un test vérifie que 3 + 3 pas donnent les mêmes poids que 6 pas d'une traite. C'est indispensable sur un portable, où une mise en veille ou une mise à jour Windows peut couper une nuit d'entraînement. La perte de validation est mesurée avec l'EMA sur des lots et un bruit fixes, pour être comparable d'un point de contrôle à l'autre.

### D-031 : modèle récompense/fin entraîné sur des séquences où les événements rares pèsent 50 %

Les séquences de 19 transitions qui contiennent une récompense non nulle ou une fin de partie ne représentent qu'une minorité des données (l'ordre de 30 % pour Snake, moins pour Breakout). Elles sont tirées avec une probabilité telle qu'elles forment 50 % des lots (`rare_fraction`), comme le demande §6.3. Sans cela, répondre toujours « 0, pas de fin » serait juste plus de 90 % du temps et le modèle n'apprendrait rien d'utile. Le F1 est mesuré sur la validation sans sur-échantillonnage, donc sur la distribution réelle. Le modèle est entraîné après le world model, dans la même commande `dream train`, et ne démarre pas si le world model s'est arrêté avant son objectif.

### D-032 : mesures de cohérence sans référence

La cohérence du rêve (D-025) repose sur deux mesures qui n'ont pas besoin du vrai jeu. **L'écart à la palette** : pour chaque pixel rêvé, la distance à la couleur la plus proche parmi celles des vraies images, moyennée sur l'image ; une table précalculée à 6 bits par canal la rend rapide, et elle vaut 0 sur les vraies images. **La validité de structure** : chaque jeu fournit, dans son propre fichier, une lecture de l'image (Snake : une couleur franche par case, une tête, une pomme, un corps d'un seul tenant relié à la tête ; Breakout : une balle 2x2, une raquette 10x2 sur sa ligne, des briques entières ou absentes, un fond noir ailleurs). La suite de conformité vérifie que 100 % des vraies images sont valides et que des images floues, bruitées ou vides ne le sont pas. Le niveau de bruit de contexte retenu est celui qui maximise la validité au dernier pas, puis minimise l'écart à la palette ; il est enregistré dans `dream.json` et relu par le rêve.

### D-033 : le réglage de l'échantillonneur se choisit sur l'imprévisible

Constat sur le MSI après 11 600 pas (GIF d'aperçu, 02/10/2026) : le rêve de Snake mange la pomme et grandit, mais **aucune nouvelle pomme n'apparaît**, donc le serpent ne grandit plus ensuite. La nouvelle pomme tombe au hasard sur l'une des quelque 250 cases libres. Avec 3 pas d'Euler déterministes, le premier pas (bruit énorme) rend la moyenne de toutes les issues possibles, une poussière de rouge sur chaque case, que les pas suivants n'ont plus assez de bruit pour départager et que l'arrondi au pixel efface. Les 3 pas de DIAMOND conviennent aux jeux Atari, presque entièrement déterminés par le passé, pas à un événement aussi aléatoire. Parades, au moment de générer et sans réentraîner : plus de pas, et l'échantillonneur stochastique d'EDM (« churn » : à chaque pas, le bruit est remonté de σ à σ·(1 + γ) avec du bruit frais, ce qui aide à trancher). `dream train --only drift` compare désormais les combinaisons (3, 5, 10 pas) x (γ = 0 ; 0,4) sur la part d'images valides juste après un événement rare, et retient la plus fiable parmi celles qui atteignent 20 images/s en jeu (15 exigées et une marge pour l'envoi au navigateur). Le rêve est compilé avec `torch.compile` pour regagner la vitesse perdue. Le réglage retenu est écrit dans `dream.json` et relu par le rêve.

### D-034 : passes adaptatives, beaucoup de passes seulement après un événement rare

Mesure sur le MSI avec le world model de Snake entraîné (100 000 pas, 03/10/2026), sur 256 transitions où une pomme vient d'être mangée : la nouvelle pomme est correctement générée dans 35 % des cas avec 3 passes, 75 % avec 5 et 96 % avec 10 ; le hasard d'EDM (γ = 0,4) n'aide pas (65 % et 90 %). Hors de ces événements, 3 passes suffisent (97 % d'images valides en général, événements compris). Or une seule pomme ratée casse un rollout pour toujours, et un rollout de 200 pas mange une quinzaine de pommes : il faut plus de 99 % de réussite par pomme pour tenir le critère des 90 % (D-025), et 10 passes partout ne laisseraient que 19 images/s. D'où la règle : l'image est générée avec peu de passes ; si le modèle récompense/fin (F1 de 0,999 sur les pommes) y voit un point marqué ou perdu, elle est regénérée avec beaucoup plus de passes, et la mémoire du modèle récompense/fin est recalculée sur la nouvelle image. Le coût moyen reste proche de celui des passes ordinaires, puisque les événements ne représentent que 4,5 % des pas, et la règle ne dépend d'aucune connaissance propre à Snake. `dream train --only drift` choisit le plus petit nombre de passes ordinaires qui atteint 99 % d'images valides hors événement, le plus petit nombre de passes après un événement qui atteint 99 % (parmi 10, 20, 40), puis mesure la vitesse moyenne en jeu. Le F1 du modèle récompense/fin, mesuré le même jour (+1 : 0,999 ; −1 : 0,974 ; fin : 0,974), confirme que ce déclencheur est fiable.

### Bilan du world model de Snake (03/10/2026)

Mesures sur le MSI après une nuit d'entraînement (100 000 pas de world model, 20 000 pas de modèle récompense/fin) et le choix automatique de l'échantillonneur (D-034) :

| Mesure | Résultat |
|---|---|
| Erreur à 1 pas sur la validation | MSE 0,00004 ; SSIM 0,999 |
| Passes ordinaires : images valides hors événement | 3 passes : 100 % ; 5 passes : 100 % |
| Passes après un événement rare : nouvelle pomme correcte | 10 : 96 % ; 20 : 99 % ; 40 : 100 % |
| Réglage retenu | 3 passes, 20 après un événement, bruit de contexte 0,15 |
| Vitesse en jeu (un rêve, modèle récompense/fin compris) | 44 images/s |
| Cohérence sur 200 pas (46 rollouts) | 100 % d'images valides au dernier pas ; écart à la palette 0 |
| F1 du modèle récompense/fin | +1 : 0,999 ; −1 : 0,974 ; fin : 0,974 |

**Verdict : cohérent sur 200 pas** (critère de D-025). Reste à vérifier en jeu interactif dans le navigateur (`dream play`, §7 : « Snake jouable dans le navigateur à 15 FPS ou plus »).

**Essai de `dream play` sur le MSI (03/10/2026, vidéo de 89 s envoyée par Mohamed)** : le serpent obéit aux flèches, mange, grandit (jusqu'à 9 pommes et 176 pas dans une même partie), la nouvelle pomme réapparaît à chaque fois, et la mort contre un mur est prédite (score −1, fin de partie). La vitesse de génération affichée varie de 18 à 38 images/s : elle baisse brièvement juste après une pomme mangée (image regénérée avec 20 passes) et reste au-dessus des 15 exigées. **Critère d'acceptation de la semaine 2 atteint pour Snake** : jouable dans le navigateur à plus de 15 images/s, cohérent sur 200 pas.

### D-035 : vérifier que le rêve tire son hasard comme le vrai jeu

Demande de Mohamed. Faire réapparaître la pomme ne suffit pas : si le rêve la plaçait plus souvent dans certaines zones, un agent entraîné dans le rêve pourrait apprendre une préférence qui n'existe pas dans le vrai jeu. Chaque jeu peut lire sur une image l'issue de son tirage au hasard (`random_outcome` ; Snake : la case de la nouvelle pomme). Sur jusqu'à 1 024 contextes de validation pris juste après un point marqué, on compare la case choisie par le vrai jeu et celle choisie par le rêve, à partir des mêmes images, regroupées en 16 zones de l'écran ; l'écart est la distance de variation totale, et sa significativité un test de permutation (2 000 permutations). Le rapport de dérive affiche les deux cartes côte à côte et conclut « aucune différence détectable » si p ≥ 0,05. Écarté : un test du χ² case par case, qui demanderait bien plus de tirages pour 256 cases.

### Bilan du world model de Breakout, et hasard de Snake (04/10/2026)

**Breakout** (une nuit sur le MSI) : cohérent sur 200 pas, 98 % d'images valides au dernier pas ; images ordinaires valides à 100 % avec 3 passes ; images après une brique cassée valides à 99 % dès 10 passes (l'événement est rare mais prévisible, plus de passes n'apporte rien) ; réglage retenu : 3 passes, 10 après un événement, sans bruit de contexte ; 47 images/s en jeu ; F1 du modèle récompense/fin : 1,000 sur les briques et sur les fins (pas de récompense −1 dans ce jeu).

**Snake, rapport refait avec la mesure du hasard (D-035)** : toujours cohérent (98 % d'images valides au pas 200 ; 100 % au premier passage, l'écart vient du tirage des rollouts) ; réglage retenu : 3 passes, 20 après un événement, bruit de contexte 0,15 ; 40 images/s. Sur 1 009 nouvelles pommes, l'écart entre les répartitions du rêve et du vrai jeu vaut 0,074 (16 zones) avec p = 0,335 : **aucune préférence détectable du rêve dans le placement de la pomme**. Un agent entraîné dans le rêve ne pourra donc pas exploiter un biais de placement.

**Semaine 2 terminée** : world models et modèles récompense/fin des deux jeux, dérive mesurée et cohérente sur 200 pas, `dream play` validé sur le MSI.

---

## Semaine 3 : agent dans le rêve, évaluation dans le vrai jeu

Plan détaillé validé par Mohamed le 04/10/2026 (`docs/SEMAINE3.md`), avec les réponses suivantes à ses questions A à C.

### D-036 : l'agent est évalué en tirant ses touches au sort

L'agent est évalué comme il a appris : à chaque pas, il tire sa touche selon les probabilités de son acteur. Jouer toujours la touche la plus probable peut enfermer une politique apprise dans une boucle (un serpent qui tourne en rond) ; le score obtenu ainsi est donné à titre indicatif dans le rapport, sur les mêmes graines. Chaque partie a sa propre graine de tirage, pour que l'évaluation soit reproductible.

### D-037 : pas de référence entraînée dans le vrai jeu en semaine 3

La référence optionnelle (§6.7), le même agent entraîné dans le vrai jeu, demande une boucle d'apprentissage dans le vrai jeu et une nuit de calcul par jeu, sans rien apporter au critère d'acceptation. Elle est reportée en semaine 4, si le temps le permet.

### D-038 : une nuit d'apprentissage par jeu

Environ 25 000 mises à jour, chacune sur un lot de 32 trajectoires imaginées de 15 pas ; la valeur est confirmée par l'essai de 30 minutes sur le MSI. La courbe d'apprentissage mesurée après coup dans le vrai jeu, sur les checkpoints gardés, dira si c'était assez.


### D-039 : ce que l'agent reprend de DIAMOND

Encodeur de 4 niveaux (32, 32, 64, 64 canaux, un bloc résiduel puis une réduction de moitié par niveau), mémoire LSTM de 512, têtes acteur et critique initialisées à zéro ; AdamW (lr 1e-4, sans weight decay), écrêtage des gradients à 100 ; perte du critique en erreur quadratique sur les λ-returns, avantage calculé sans gradient. L'agent ne voit que les images, pas les touches passées. La mémoire est mise en route sur les 3 premières images du contexte, la 4e est la première qu'il voit pour décider. Les récompenses prédites sont déjà dans {−1, 0, +1} : l'écrêtage par le signe de DIAMOND n'a rien à faire.

### D-040 : une partie finie dans le rêve est masquée, pas relancée

DIAMOND relance aussitôt une partie finie dans l'imagination, à partir d'un nouveau contexte réel. Ici, les pas qui suivent une fin prédite sont exclus des pertes et des statistiques : c'est plus simple et sans biais, pour un coût faible (des images générées pour rien) tant que peu de trajectoires finissent en 15 pas. La part de trajectoires finies est suivie dans TensorBoard ; si elle dépassait la moitié, la relance deviendrait rentable.

### D-041 : graines d'évaluation, et score rêvé mesuré depuis les mêmes départs

Les 100 parties d'évaluation utilisent les graines consécutives à partir de 1 000 000 000, en sautant toute graine déjà utilisée par la collecte : l'agent n'est jamais jugé sur une partie présente dans les données du world model. Les trois politiques jouent les mêmes graines, et chaque partie a son propre générateur de tirages (aléatoire et agent), pour que le résultat d'une partie ne dépende pas des autres. Pour l'écart rêve / réalité, l'agent rejoue ces mêmes parties dans le rêve, à partir de la première image de chaque graine (contexte complété comme en début d'épisode, D-015) et jusqu'à la fin prédite ou à la même limite de pas que le vrai jeu : les deux scores portent ainsi sur les mêmes départs.

### D-042 : pendant l'imagination, rien n'est généré pour une partie finie

Premier essai sur le MSI (04/10/2026) : 0,22 mise à jour par seconde au lieu d'environ 1, soit 31 h pour 25 000 mises à jour. Deux gaspillages expliquent une bonne part de l'écart. D'abord, le rêve continuait de générer les parties déjà finies, alors que leurs pas sont masqués (D-040) ; au début de l'apprentissage, 70 % des trajectoires finissent en 15 pas. Ensuite, une image où le modèle récompense/fin prédit une mort était regénérée avec 20 passes (D-034), alors que la partie s'arrête là et que cette image ne sert plus. Avec 32 parties en parallèle, presque chaque pas contient un tel événement. Désormais, l'imagination et le score rêvé de `dream eval` indiquent au rêve les parties encore en cours : seules celles-ci sont générées, et seules les images qui ne terminent pas la partie sont regénérées. Le résultat est identique pour les pas qui comptent. Sans cette indication (mesure de la dérive, `dream play`), le rêve se comporte exactement comme avant.

### D-043 : bonus d'entropie de 0,01 au lieu de 0,001, et une nuit fixée en heures

Premier essai sur le MSI (04/10/2026) avec la valeur de DIAMOND (0,001) : l'entropie de la politique passe de 1,5 (presque le hasard, ln 5 = 1,61) à 0,01 en 300 mises à jour. L'agent a appris à ne plus mourir (fins de partie dans 14 % des trajectoires au lieu de 69 %), puis s'est figé : il ne tente plus rien de nouveau, et les points imaginés stagnent vers 0. Dans Snake, la mort (−1) arrive vite et souvent ; elle pousse la politique à se figer bien avant qu'elle ait découvert les pommes, ce qui n'arrive pas sur Atari, où DIAMOND écrête les récompenses et où les parties finissent rarement. Le poids du bonus passe à 0,01, la valeur courante des méthodes acteur-critique (A2C) ; le cahier des charges présente ces valeurs comme un point de départ (§6.6). Une expérience de contrôle sur le vrai jeu, faite sur le processeur, n'a pas reproduit l'effondrement en 250 mises à jour : trop lente ici pour trancher, elle a été arrêtée. Le critère reste le même : l'entropie doit rester nettement au-dessus de 0 pendant les premiers milliers de mises à jour, sinon le poids passe à 0,03. Enfin, même avec D-042, 25 000 mises à jour ne tiennent pas en une nuit : l'apprentissage est lancé pour une durée fixe (`--hours 9`), et la courbe d'apprentissage réelle dira si c'était assez (D-038).

### Bilan de l'agent de Snake (04/10/2026)

Une nuit sur le MSI : 16 554 mises à jour en 9 h (0,5 à 0,7 mise à jour par seconde), bonus d'entropie 0,01 (D-043), rêve à 3 passes, 20 après un événement. Évaluation `dream eval` sur 100 parties à graines fixes :

| Politique | Moyenne | Écart-type | IC 95 % |
|---|---|---|---|
| Aléatoire | −0,94 | 0,24 | [−0,98 ; −0,89] |
| Heuristique | +49,33 | 14,20 | [+46,54 ; +52,02] |
| Agent du rêve | −0,11 | 0,98 | [−0,30 ; +0,09] |
| Agent, touche préférée (indicatif) | +0,11 | 0,37 | [+0,05 ; +0,19] |
| Agent, dans le rêve (mêmes départs) | +0,26 | 1,36 | [+0,01 ; +0,54] |

**Critère de la semaine 3 atteint pour Snake** : les intervalles de l'agent et du hasard sont disjoints. Mais l'agent est faible : il a surtout appris à ne pas mourir, et mange en moyenne moins d'une pomme par partie, très loin de l'heuristique. Trois constats pour la suite. (1) L'apprentissage est instable : les points imaginés montent jusqu'à +0,69 par trajectoire, puis retombent vers 0 en une centaine de mises à jour, deux fois au moins, dont une juste avant la fin de la nuit ; la courbe réelle (20 parties par checkpoint, de −0,85 à 0,00) est trop bruitée pour le confirmer ou l'infirmer. (2) Le rêve surestime légèrement l'agent (+0,26 contre −0,11 sur les mêmes départs) : piste pour l'analyse des exploits du rêve en semaine 4. (3) En jouant toujours sa touche préférée, l'agent meurt rarement mais ne mange presque pas, signe d'une stratégie de survie en boucle.

### D-044 : mémoire de l'agent pendant une partie entière, choisie dans le rêve

L'agent n'apprend qu'avec 4 à 18 images en mémoire : 3 de mise en route, puis 15 pas imaginés. En évaluation, il joue des parties de plusieurs centaines de pas avec une mémoire (LSTM) qui ne repart jamais de zéro, une situation qu'il n'a jamais rencontrée. Les chiffres de Snake vont dans ce sens : jusqu'à +0,69 point en 15 pas imaginés, mais seulement +0,26 sur une partie entière rêvée depuis le début. Deux façons de jouer sont donc comparées : la mémoire continue, et une mémoire glissante où, à chaque pas, la mémoire repart de zéro et relit les 16 dernières images, ce qui reste dans ce que l'agent connaît. Le choix se fait sur le score dans le rêve, sur les mêmes départs que l'évaluation ; le vrai jeu ne sert qu'à mesurer le résultat de la mémoire retenue, pour ne pas choisir sur l'examen. Dans les deux cas, la partie commence comme à l'entraînement : la première image, répétée, met la mémoire en route (la première évaluation de Snake démarrait sans cette mise en route).

**Résultat de D-044 sur l'agent de Snake (05/10/2026, même agent, sans réentraîner) :** dans le rêve, sur les mêmes 100 départs, la mémoire glissante de 16 images marque +0,53 contre +0,34 pour la mémoire continue ; elle est retenue. Dans le vrai jeu, l'agent passe de −0,11 [−0,30 ; +0,09] à +0,11 [−0,12 ; +0,36]. Le gain va dans le sens prévu, mais il est faible et les intervalles se chevauchent : la mémoire n'est pas le frein principal.

### D-045 : un critique de référence lent, un frein sur les gradients, et le meilleur agent gardé

Lecture des courbes TensorBoard de la nuit de Snake (05/10/2026) : les effondrements ne viennent pas de l'entropie, stable entre 0,78 et 0,83 pendant les phases de progrès, mais du critique. Entre 11 000 et 15 250 mises à jour, les points imaginés restent vers +0,65 par trajectoire, alors que la valeur estimée par le critique monte de 0,17 à 6,4, soit environ trois fois la vraie valeur ; la norme des gradients suit, de 0,9 à 63, puis tout s'effondre (valeur −0,2, norme 2) et le cycle recommence. Le critique estime la suite d'une trajectoire avec ses propres prédictions : une surestimation se nourrit d'elle-même, et comme l'acteur partage l'encodeur et la mémoire, les gradients géants du critique finissent par le détruire. Trois parades. D'abord, la suite des λ-returns est estimée par un critique de référence, une copie de l'agent qui rattrape le vrai à 2 % par mise à jour (comme le « slow critic » de DreamerV3) ; il est rejoué sur les images de la trajectoire, sans gradient. Ensuite, l'écrêtage des gradients passe de 100 à 10 : les normes ordinaires restent entre 1 et 15, seuls les coups de volant sont freinés. Enfin, l'agent dont la moyenne des points imaginés sur 500 mises à jour est la plus haute est gardé (`best.pt`), et c'est lui que `dream eval` évalue : le choix ne regarde que le rêve. Le réglage automatique de l'entropie, envisagé avant cette lecture, est abandonné, faute de cause. Écarté aussi : séparer l'acteur et le critique en deux réseaux, qui doublerait le calcul sans traiter la surestimation.

### Bilan de l'agent de Snake après D-045 (05/10/2026)

Une nuit sur le MSI avec le critique de référence, l'écrêtage à 10 et le meilleur agent gardé : 14 272 mises à jour en 9 h (0,45 maj/s), aucun effondrement, points imaginés de +0,86 à +0,96 par trajectoire en fin de nuit. Meilleur agent selon le rêve : mise à jour 14 268. Évaluation sur les mêmes 100 graines :

| Politique | Moyenne | Écart-type | IC 95 % |
|---|---|---|---|
| Aléatoire | −0,94 | 0,24 | [−0,98 ; −0,89] |
| Heuristique | +49,33 | 14,20 | [+46,54 ; +52,02] |
| Agent du rêve (mémoire glissante, retenue dans le rêve) | **+10,05** | 5,38 | [+9,03 ; +11,10] |
| Agent, touche préférée (indicatif) | +14,11 | 6,13 | [+12,88 ; +15,29] |
| Agent, dans le rêve (mêmes départs) | +14,51 | 24,43 | [+10,74 ; +20,08] |

Dans le rêve, la mémoire glissante marque +14,51 contre +13,18 pour la mémoire continue. Courbe d'apprentissage réelle (20 parties par checkpoint) : +0,10 à 2 500, +1,45 à 5 000, +3,00 à 7 500, +6,75 à 10 000, +6,35 à 12 500, +10,75 à 14 272 : elle monte encore à l'arrêt, plus d'heures donneraient un meilleur agent.

L'agent passe de −0,11 à **+10,05** pommes par partie : il mange réellement, environ cinq fois moins que l'heuristique, qui lit l'état interne du jeu. Les parades de D-045 sont la cause principale du progrès (la mémoire glissante n'apportait que +0,2). Deux constats pour la semaine 4. D'abord, le rêve surestime l'agent d'environ 4,5 pommes par partie, avec une dispersion bien plus grande que dans le vrai jeu (écart-type 24 contre 5) : certaines parties rêvées rapportent beaucoup plus que dans la réalité, piste directe pour l'analyse des exploits du rêve. Ensuite, jouer toujours la touche préférée fait maintenant mieux que le tirage (+14,11 contre +10,05), l'inverse du premier agent : la règle de D-036 reste la référence officielle, faute d'avoir fait ce choix avant de voir les résultats ; le choisir dans le rêve, comme la mémoire, serait légitime.

### Bilan de l'agent de Breakout (06/10/2026)

Une nuit sur le MSI avec les réglages de D-045 : 20 448 mises à jour en 9 h (0,63 maj/s), aucun effondrement, mais un plateau dès ~8 000 mises à jour (points imaginés vers +0,30 par trajectoire de 15 pas). Meilleur agent selon le rêve : mise à jour 7 897. Évaluation sur 100 graines fixes (32 briques au maximum) :

| Politique | Moyenne | Écart-type | IC 95 % |
|---|---|---|---|
| Aléatoire | +0,26 | 0,46 | [+0,18 ; +0,35] |
| Heuristique | +28,42 | 3,29 | [+27,77 ; +29,06] |
| Agent du rêve (mémoire glissante, retenue dans le rêve) | **+18,94** | 10,90 | [+16,80 ; +21,04] |
| Agent, touche préférée (indicatif) | +26,32 | 7,53 | [+24,79 ; +27,72] |
| Agent, dans le rêve (mêmes départs) | +16,45 | 9,83 | [+14,56 ; +18,38] |

Dans le rêve, la mémoire glissante marque +16,45 contre +11,30 pour la mémoire continue. Courbe réelle (20 parties par checkpoint) : +0,60 à 2 500, +10,45 à 5 000, +20,45 à 7 500, puis un plateau entre +15 et +23 jusqu'à 20 448, cohérent avec le plateau vu dans le rêve.

**Critère de la semaine 3 atteint pour Breakout**, et donc pour les deux jeux. L'agent casse en moyenne 19 briques sur 32, deux tiers du score de l'heuristique ; en jouant toujours sa touche préférée, il en casse 26, presque autant qu'elle. Contrairement à Snake, le rêve sous-estime ici l'agent (+16,45 contre +18,94) : le sens de l'écart rêve / réalité dépend du jeu, constat central pour l'analyse de la semaine 4. Dans les deux jeux, la touche préférée bat le tirage au sort : choisir cette règle dans le rêve, comme la mémoire (D-044), est la première amélioration à proposer. Le plateau de Breakout s'explique probablement par l'horizon de 15 pas, plus court que l'aller-retour de la balle (environ 30 pas) : l'agent ne voit souvent pas, dans le rêve, la brique que rapporte un bon renvoi.

**Semaine 3 terminée** : `dream agent` et `dream eval` fonctionnent sur les deux jeux, l'agent entraîné uniquement dans le rêve bat nettement le hasard dans le vrai jeu (Snake : +10,05 contre −0,94 ; Breakout : +18,94 contre +0,26), et le test « rêve pur » garantit qu'il n'a jamais touché au vrai jeu pendant son apprentissage.

---

## Semaine 4 : analyse, démo, finition

Plan détaillé validé par Mohamed le 06/10/2026 (`docs/SEMAINE4.md`), avec les réponses suivantes à ses questions A à D.

### D-046 : dépôt public en fin de semaine, poids publiés dans une release GitHub

Une personne extérieure ne peut ni cloner un dépôt privé ni y télécharger des fichiers. Le dépôt sera rendu public à la fin de la semaine (licence MIT, D-013), et les poids pré-entraînés de chaque jeu publiés comme fichiers d'une release GitHub : gratuit, sans compte supplémentaire, et versionné avec le code. Écarté : Hugging Face, qui demande un compte de plus ; Git LFS, dont les quotas gratuits sont faibles.

### D-047 : le test d'installation par une personne extérieure, à défaut sur une installation vierge

Le critère parle d'une personne extérieure : si possible, quelqu'un d'autre suit le README sur son propre ordinateur, chronomètre et note chaque blocage. À défaut, Mohamed le fait sur une distribution WSL neuve, sans rien sauter. Un premier test est fait au préalable dans un environnement vierge sans carte graphique, pour corriger les blocages évidents.

### D-048 : la politique de l'agent choisie dans le rêve, l'horizon de 30 pas en bonus

Le choix entre tirage au sort et touche préférée est fait dans le rêve, comme celui de la mémoire (D-044), sans réentraîner ; le score officiel de D-036 reste affiché. L'horizon de 30 pas pour Breakout ne sera essayé qu'une fois le critère de la semaine atteint.

### D-049 : l'habillage décoratif en bonus seulement

Un rendu plus joli, à l'affichage seulement (D-021), ne sera fait qu'après le critère : il est cosmétique, et le pixel art actuel est lisible.

### D-050 : comment les exploits du rêve sont mesurés

Deux mesures complémentaires, faites par `dream eval` avec la politique officielle de l'agent. **À touches identiques** : l'agent joue dans le rêve, ses touches sont rejouées dans le vrai jeu depuis la même première image, et les points et fins de partie des deux côtés sont comparés pas à pas, appariés à un pas près (une image rêvée un peu floue peut décaler un événement d'un pas). La comparaison s'arrête à la fin de l'une des deux parties, ou au premier hasard tiré en cours de partie (Snake : la nouvelle pomme, D-025) ; Breakout ne tirant au hasard qu'au départ, ses parties restent comparables jusqu'au bout. Un point inventé par le rêve, ou une mort qu'il oublie, est un exploit, gardé en GIF rêve | vrai jeu. **Pas à pas, sur les vraies parties de l'agent** : le rêve prédit chaque point et chaque fin à partir des 4 vraies images d'avant ; cette mesure isole l'erreur de prédiction, sans dérive possible, là où l'agent joue réellement. Écarté : comparer les parties entières, qui confondrait les exploits avec la divergence légitime due au hasard.

### D-051 : rêve et vrai jeu partent des mêmes 4 vraies images

Les GIF des premiers « exploits » de Breakout (06/10/2026) montrent la balle rêvée décalée de 4 pixels de la vraie dès les premiers pas, toutes briques intactes. Au départ, le jeu tire au hasard le sens horizontal de la balle, et une seule image ne le montre pas : partir de la première image répétée (D-015, D-041) obligeait le rêve à deviner, et il se trompait environ une fois sur deux. Ces faux exploits faussaient la comparaison à touches identiques et, probablement, le score rêvé de Breakout (sous-estimé). Désormais, la vraie partie joue d'abord 3 pas de la touche « rien », et le rêve part de ces 4 vraies images, comme son contexte d'entraînement ; la mémoire de l'agent est mise en route sur les 3 premières. Cela vaut pour le score rêvé, le choix de la mémoire et de la politique, et la recherche des exploits ; l'évaluation officielle dans le vrai jeu ne change pas. En plus, à chaque pas, on note si les deux images sont encore identiques (au plus 3 pixels différents) : un désaccord sur un point ou une fin de partie entre images synchronisées est une erreur du rêve à ce pas, alors qu'après l'écart il relève de la dérive (D-050). Enfin, les 3 parties rêvées les plus rémunératrices sont gardées en GIF, pour voir ce qui gonfle le score rêvé de Snake (écart-type 77).

### Bilan des exploits du rêve (06/10/2026, après D-051)

`dream eval` relancé sur les deux jeux avec le départ commun sur 4 vraies images. Les scores officiels ne changent pas (Snake +10,05, Breakout +18,94) ; la politique retenue dans le rêve est désormais la touche préférée pour les deux jeux, qui fait aussi mieux dans le vrai jeu (Snake +14,11, Breakout +24,71).

**Snake : le rêve surestime à cause de quelques parties dégénérées.** Score rêvé +20,25 (tirage) avec un écart-type de 57, contre +10,05 en vrai. Les trois parties rêvées les plus rémunératrices rapportent +482, +258 et +159 points ; leurs GIF montrent un rêve sorti des règles : plusieurs pommes à la fois, un corps épais ou en blocs. Sans ces trois parties, la moyenne rêvée tombe vers +11,6, proche du vrai jeu. À touches identiques, avant la première pomme, rêve et vrai jeu concordent parfaitement (100 points sur 100, aucune image écartée sur 998 pas). Pas à pas, sur 3 730 vraies transitions de l'agent, les 252 pommes sont toutes prédites sans fausse alerte, mais **8 morts sur 20 sont oubliées** (une fausse alerte) : le modèle récompense/fin, juste à 97 % sur les données de collecte (D-034), rate 40 % des morts de l'agent, qui meurt autrement que les politiques de collecte (contre son propre corps, devenu long). Mécanisme le plus probable : une mort oubliée laisse le rêve continuer dans un état impossible (serpent qui se traverse), qui dégénère ensuite en images où les pommes s'enchaînent.

**Breakout : le rêve sous-estime à cause de la dérive, sans exploit.** Score rêvé +12,46 (tirage), contre +18,94 en vrai. À touches identiques, sur 32 260 pas comparables, les images restent synchronisées pendant 26 911 pas ; elles s'écartent dans 64 parties sur 100, après 246 pas en médiane. Tant que les images sont synchronisées : aucun point inventé, aucune mort oubliée, 4 points manqués. Toutes les autres différences viennent après l'écart (53 points inventés, 85 manqués, 60 morts oubliées) : c'est de la dérive, sur des parties longues (jusqu'à 1 000 pas). Pas à pas, sur 13 840 vraies transitions : 378 briques sur 387 prédites, une fausse alerte, 11 fins sur 11.

**Conclusion pour la question de recherche :** l'écart rêve / réalité n'a pas la même cause dans les deux jeux. Dans Breakout, jeu déterministe à longues parties, c'est la dérive lente du rêve ; dans Snake, ce sont des erreurs rares mais graves du modèle récompense/fin sur la distribution de l'agent, qui ouvrent la porte à des états impossibles, et l'agent y gagne beaucoup.
