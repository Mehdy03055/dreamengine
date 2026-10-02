# DreamEngine : contexte pour Claude Code

## Sources de vérité (à lire avant toute action)

1. `docs/CAHIER_DES_CHARGES.pdf` : le cahier des charges. **Il prime sur tout le reste.** Lis-le en entier, en particulier la section 0 (règles de travail).
2. `docs/PLAN.md` : le plan de réalisation, étape par étape. **Statut : proposition, pas encore validée par Mohamed.**
3. `docs/GUIDE_DREAMENGINE.pdf` : guide pédagogique des concepts (pour Mohamed, pas une spécification).

## État du projet

- Aucun code produit pour l'instant. Seul le kit de la semaine 0 existe : `docs/SEMAINE0.md` (procédure) et `scripts/semaine0/` (vérification WSL, test Pygame, banc d'essai d'un U-Net de ~4 M de paramètres).
- Prochaine étape : Mohamed exécute `docs/SEMAINE0.md` sur le MSI et transmet `runs/semaine0/rapport_wsl.txt` ; Claude en tire les décisions de la semaine 0 dans `docs/DECISIONS.md`. Puis réponses de Mohamed aux « Questions à trancher avant de coder » en fin de `PLAN.md`, puis validation du plan de la semaine 1.
- Le PyTorch de PyPI est compilé pour CUDA 13 : il faut un pilote NVIDIA 580 ou plus sur le MSI.
- **N'écris pas de code avant que Mohamed ait validé le plan de la semaine.**

## Matériel

- **Machine cible : MSI Cyborg 15 A13V** (Windows 11, 16 Go de RAM, RTX 4050 6 Go ou RTX 4060 8 Go selon la variante, à confirmer avec `nvidia-smi`). Environnement de travail prévu : WSL2 Ubuntu. Entraînements complets, mesure des FPS, démo.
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

- **29/09/2026** : lecture du cahier des charges ; création du dépôt GitHub privé `Mehdy03055/dreamengine` (pas encore de licence : MIT envisagée, à décider par Mohamed) ; rédaction de `docs/PLAN.md` et de `docs/GUIDE_DREAMENGINE.pdf`.
- **Vérification du Mac** : Apple M2, 8 Go de RAM, environ 11 Go de disque libre. Suffisant pour coder et tester, pas pour les entraînements complets.
- **30/09/2026** : identification du PC cible (MSI Cyborg 15 A13V). Claude Desktop installé sur ce PC après correction de l'erreur `0x80073CFF` (réglage de registre `HKLM\SOFTWARE\Policies\Microsoft\Windows\Appx\AllowAllTrustedApps = 1`). Si l'erreur revient, chercher un compte d'école ou d'entreprise (inscription MDM) qui réimpose ce réglage.
- **Points ouverts** : les 7 « Questions à trancher avant de coder » à la fin de `docs/PLAN.md`. Mohamed n'y a pas encore répondu.
- **Git** : sur le Mac, les commits sont signés avec une adresse e-mail relais Apple (`@privaterelay.appleid.com`), qui n'est pas rattachée au profil GitHub. Sur le PC, configurer `git config user.name` et `user.email` avec l'adresse souhaitée par Mohamed.

## Langue

Mohamed travaille en français : réponses, documentation et messages de commit en français.
