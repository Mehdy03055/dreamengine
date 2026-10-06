# DreamEngine : contexte pour Claude Code

## Sources de vérité (à lire avant toute action)

1. `docs/CAHIER_DES_CHARGES.pdf` : le cahier des charges. **Il prime sur tout le reste.** Lis-le en entier, en particulier la section 0 (règles de travail).
2. `docs/PLAN.md` : le plan de réalisation, étape par étape. **Statut : proposition, pas encore validée par Mohamed.**
3. `docs/GUIDE_DREAMENGINE.pdf` : guide pédagogique des concepts (pour Mohamed, pas une spécification).

## État du projet

- **Semaine 0 terminée (02/10/2026)** : décisions D-001 à D-006 dans `docs/DECISIONS.md`. MSI A13VF (RTX 4060 Laptop 8 Go), WSL2 Ubuntu 24.04, dépôt dans `~/dreamengine` sous WSL. Semaine 2 tenable (100k pas ≈ 3,7 h au batch 64 avec `torch.compile`, inférence à 81 images/s).
- **Semaine 1 terminée (02/10/2026)** : étapes 1.1 à 1.10 (96 tests, CI verte), décisions D-007 à D-024, bilan chiffré en fin de `docs/DECISIONS.md`. Collecte complète faite sur le MSI : 1 M de transitions par jeu dans `~/dreamengine/runs/<jeu>/data/` (18 s pour Snake, 11 s pour Breakout). GIF des deux jeux dans `docs/gifs/` et le README.
- **Semaine 2 (plan `docs/SEMAINE2.md` validé, D-025 à D-032)** : étapes 2.1 à 2.7 codées et testées (130 tests) le 02/10/2026. `dream train --game <jeu>` enchaîne world model (reprise automatique, `--hours`), modèle récompense/fin, puis mesure de la dérive (rapport `runs/<jeu>/world_model/drift.md`).
- 2.8 terminée (03/10/2026) : **rêve de Snake cohérent sur 200 pas** (100 % d'images valides au pas 200, 46 rollouts), 44 images/s en jeu, avec passes adaptatives (3 passes, 20 après un événement, D-034). Bilan chiffré en fin de `docs/DECISIONS.md`.
- 2.9 validée sur le MSI (03/10/2026) : Snake jouable dans le navigateur, 18 à 38 images/s, pomme qui réapparaît, mort prédite. **Critère de la semaine 2 atteint pour Snake.**
- 2.10 terminée (04/10/2026) : Breakout cohérent sur 200 pas (98 %), 47 images/s, F1 1,000. Hasard de Snake fidèle au vrai jeu (p = 0,335, D-035). **Semaine 2 terminée.**
- **Semaine 3 (plan `docs/SEMAINE3.md` validé le 04/10/2026, D-036 à D-038)** : agent acteur-critique entraîné uniquement dans le rêve (`dream agent`), évalué dans le vrai jeu (`dream eval`, rapport `runs/<jeu>/report.md`). Étapes 3.1 à 3.6 codées et testées le 04/10/2026 (181 tests), décisions D-039 à D-045. Premier essai sur le MSI (04/10/2026) : 0,22 maj/s et politique figée (entropie 0,01 en 300 maj). Corrections : D-042 (rien n'est généré pour une partie finie), D-043 (entropie 0,01, nuit fixée en heures). Deuxième essai (nuit du 04/10/2026, `--restart --hours 9`) : 0,71 maj/s (x 3,2), entropie stable vers 1,4, points imaginés en hausse (−0,61 à −0,34 en 650 maj). Fin de la nuit : 16 554 maj (arrêt sur durée, 0,51 maj/s). Apprentissage instable dans le rêve : points imaginés jusqu'à +0,69 (fins 9 %) vers 12 800 et 16 050 maj, mais retombées à ~0 (fins ~18 %), dont une juste avant la fin. `dream eval` Snake (04/10/2026) : agent −0,11 [−0,30 ; +0,09] contre hasard −0,94 [−0,98 ; −0,89], heuristique +49,3 : **critère atteint pour Snake**, mais agent faible (survie, < 1 pomme par partie) ; rêve +0,26 sur les mêmes départs. Bilan en fin de `docs/DECISIONS.md`. Mohamed a choisi d'améliorer Snake d'abord (05/10/2026). A) mémoire glissante de 16 images choisie dans le rêve (D-044) : agent réel +0,11 [−0,12 ; +0,36], gain faible. B) TensorBoard : effondrements causés par le critique qui s'emballe (valeur 0,17 → 6,4), pas par l'entropie ; parades D-045 (critique de référence EMA 0,98, écrêtage 10, best.pt selon le rêve), codées (181 tests). Nuit D-045 lancée le 05/10/2026 : à 4 000 maj, points imaginés +0,14, fins 5 %, entropie 0,9, valeur stable vers 0,08 (plus d'emballement), 0,58 maj/s ; progrès plus lent au début. Fin de nuit : 14 272 maj (0,45 maj/s), **aucun effondrement**, points imaginés +0,86 à +0,96 en fin de nuit (meilleur : maj 14 268, +0,920 sur 500 maj, contre des pics à +0,69 la nuit précédente), valeur montée à 5,1 puis revenue seule vers 3, entropie 0,36, encore en progrès à l'arrêt. `dream eval` (05/10/2026) : **agent +10,05 [+9,03 ; +11,10]** (contre −0,11 avant D-045), touche préférée +14,11, rêve +14,51 (écart-type 24 : surestimation, piste d'exploits), courbe réelle croissante jusqu'à +10,75. Bilan en fin de `docs/DECISIONS.md`. Nuit Breakout (05-06/10/2026, `--restart --hours 9`) : 20 448 maj (0,63 maj/s), stable, mais plateau dès ~8 000 maj : points imaginés ~+0,30 par trajectoire, fins ~14 %, entropie ~0,72, valeur ~1,67 ; meilleur agent maj 7 897 (+0,314). `dream eval` Breakout (06/10/2026) : **agent +18,94 [+16,80 ; +21,04]** contre hasard +0,26, heuristique +28,42, touche préférée +26,32, rêve +16,45 (le rêve sous-estime ici, l'inverse de Snake). **Semaine 3 terminée (06/10/2026) : critère atteint sur les deux jeux.** Bilans en fin de `docs/DECISIONS.md`. 
- **Semaine 4 (plan `docs/SEMAINE4.md` validé le 06/10/2026, D-046 à D-049)** : poids pré-entraînés (release GitHub, dépôt rendu public en fin de semaine), exploits du rêve, `dream compare`, politique choisie dans le rêve, REPORT.md, README, test d'installation. Étape 4.1 codée (dream export, dream download, dream play sans données ; 190 tests). Poids publiés le 06/10/2026 (release poids-v1, 47,4 Mo par jeu, SHA-256 dans configs/<jeu>.yaml). Étapes 4.2, 4.3 et 4.5 codées (moteur de comparaison, exploits D-050, politique choisie dans le rêve ; 194 tests). `dream eval` relancé le 06/10/2026 : Snake, rêve choisit tirage + mémoire glissante (+23,17, écart-type 77 : queue lourde, parties rêvées géantes) alors que la touche préférée fait mieux en vrai (+14,11 contre +10,05) ; exploits à touches identiques inutilisables sur Snake (974 pas comparables : arrêt à la 1re pomme). Breakout : rêve choisit touche préférée + mémoire continue, réel +24,71 ; 50 points inventés, 81 morts oubliées sur 25 636 pas, probablement surtout de la dérive. Cause trouvée sur les GIF de Breakout : sens initial de la balle invisible sur une seule image. Corrigé par D-051 (départ commun sur 4 vraies images, synchronisation des images, GIF des parties rêvées extrêmes ; 196 tests). Prochaine action de Mohamed : relancer `dream eval` sur les deux jeux. Ensuite : 4.4 dream compare.
- `docs/COMPRENDRE_DREAMENGINE.pdf` : document de compréhension pour Mohamed (semaines 0 à 2).
- Pistes pour l'après-projet, discutées le 03/10/2026, à écrire dans la section « Perspectives » de `docs/REPORT.md` en semaine 4 : (1) publier les passes adaptatives (D-034) avec la mesure du hasard (D-035) ; (2) rêve exécuté dans le navigateur (distillation à 1 passe, ONNX, WebGPU) ; (3) Tetris comme jeu très aléatoire ; (4) comparaison à DIAMOND sur Atari ; (5) collecte itérative, ensembles de world models contre les exploits ; (6) un world model multi-jeux ; (7) règles modifiables par texte. Recommandation donnée : 1 puis 2.
- Retours de Mohamed déjà intégrés : mode humain plus lent avec pause au départ (D-020), museau et pomme arrondis (D-021). Habillage décoratif prévu à l'affichage seulement, en semaine 4.
- Mohamed avance pas à pas : lui donner une seule étape à la fois, commandes à copier-coller, et dire exactement quoi renvoyer. Il ne connaît pas forcément le vocabulaire technique : l'expliquer simplement.
- **N'écris pas de code avant que Mohamed ait validé le plan de la semaine.**

## Matériel

- **Machine cible : MSI Cyborg 15 A13VF** (Windows 11, 16 Go de RAM dont 10 pour WSL, RTX 4060 Laptop 8 Go, pilote 610). Environnement de travail : WSL2 Ubuntu 24.04, `torch.compile` fonctionnel. Entraînements complets, mesure des FPS, démo.
- **Machine d'appoint : Mac M2** (8 Go de RAM, MPS, peu de disque libre). Développement, tests, entraînements courts uniquement.
- Le code doit rester portable (`pathlib`, choix automatique du device `cuda` > `mps` > `cpu`).

## Règles de travail (résumé du cahier des charges, §0)

- Proposer avant d'implémenter : présenter le plan détaillé de chaque semaine et attendre la validation.
- Petites étapes vérifiables : chaque étape se termine par un test qui passe ou une commande qui s'exécute, puis un commit au message clair.
- Chaque décision de conception non triviale est consignée dans `docs/DECISIONS.md` (quoi, pourquoi, alternatives écartées), en 2 ou 3 phrases.
- Ne pas sortir du périmètre : en cas d'ambiguïté, poser la question au lieu d'improviser.
- Signaler tôt tout critère d'acceptation menacé, avec une option de repli.
- Aucun secret dans le code (`.env`, ignoré par git).
- Qualité produit : `uv sync`, `--help` utile, pytest, README avec GIF.

## Historique (sessions précédentes, sur le Mac)

- **29/09/2026** : lecture du cahier des charges ; création du dépôt GitHub privé `Mehdy03055/dreamengine` (licence MIT décidée le 02/10/2026) ; rédaction de `docs/PLAN.md` et de `docs/GUIDE_DREAMENGINE.pdf`.
- **Vérification du Mac** : Apple M2, 8 Go de RAM, environ 11 Go de disque libre. Suffisant pour coder et tester, pas pour les entraînements complets.
- **30/09/2026** : identification du PC cible (MSI Cyborg 15 A13V). Claude Desktop installé sur ce PC après correction de l'erreur `0x80073CFF` (réglage de registre `HKLM\SOFTWARE\Policies\Microsoft\Windows\Appx\AllowAllTrustedApps = 1`). Si l'erreur revient, chercher un compte d'école ou d'entreprise (inscription MDM) qui réimpose ce réglage.
- **Points ouverts** : plan de la semaine 4. Idées issues de la semaine 3 : choisir tirage ou touche préférée dans le rêve (comme D-044) ; horizon plus long pour Breakout (plateau à 15 pas) ; analyse des exploits du rêve (Snake surestimé, écart-type 24 ; Breakout sous-estimé).
- **Git** : sur le Mac, les commits sont signés avec une adresse e-mail relais Apple (`@privaterelay.appleid.com`), qui n'est pas rattachée au profil GitHub. Sur le PC (WSL), les commits utilisent l'adresse anonyme GitHub `238254076+Mehdy03055@users.noreply.github.com` (D-006).

## Langue

Mohamed travaille en français : réponses, documentation et messages de commit en français.
