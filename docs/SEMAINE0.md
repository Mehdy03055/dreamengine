# Semaine 0 : procédure sur le MSI

Objectif : vérifier que le MSI Cyborg 15 peut tenir le projet (étapes 0.1 à 0.5 de [`PLAN.md`](PLAN.md)) et mesurer **avant d'écrire du code** les deux chiffres qui décident de la suite :

- le **débit d'entraînement** d'un U-Net de la taille prévue (environ 4 M de paramètres) : il dit si la semaine 2 tient dans le temps imparti ;
- la **vitesse d'inférence** en conditions de jeu : il dit si les 15 FPS de `dream play` sont atteignables.

Durée estimée : 30 à 60 minutes, dont un redémarrage et environ 3 Go de téléchargement (PyTorch).

**Avant de commencer :** PC branché sur secteur, mode performance activé dans MSI Center. Les mesures sur batterie ne valent rien.

---

## A. Windows : inventaire (étape 0.1)

Ouvrir **PowerShell** (pas besoin d'être administrateur) et coller :

```powershell
Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer, Model, @{n='RAM (Go)';e={[math]::Round($_.TotalPhysicalMemory/1GB,1)}}
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber
(Get-CimInstance Win32_Processor).Name
nvidia-smi
Get-PSDrive -PSProvider FileSystem | Select-Object Name, @{n='Libre (Go)';e={[math]::Round($_.Free/1GB,1)}}
wsl --version
wsl -l -v
```

Copier toute la sortie et la garder : elle sera jointe au rapport.

**Pilote NVIDIA :** la ligne `Driver Version` de `nvidia-smi` doit être **580 ou plus**. Le PyTorch actuel est compilé pour CUDA 13 et ne voit pas le GPU avec un pilote plus ancien. Sinon, mettre à jour le pilote (NVIDIA App ou site NVIDIA, pilote « Game Ready » ou « Studio ») avant de continuer.

## B. Windows : installer WSL2 Ubuntu (étape 0.2)

Si `wsl -l -v` ne liste pas de distribution Ubuntu en version 2, dans un PowerShell **administrateur** :

```powershell
wsl --install -d Ubuntu-24.04
```

Redémarrer, puis ouvrir « Ubuntu » depuis le menu Démarrer et créer l'utilisateur Linux.

**Mémoire de WSL :** par défaut, WSL ne prend que la moitié de la RAM (8 Go). Créer le fichier `C:\Users\<toi>\.wslconfig` avec ce contenu :

```ini
[wsl2]
memory=12GB
swap=8GB
```

Puis dans PowerShell : `wsl --shutdown`, et rouvrir Ubuntu.

## C. Ubuntu : outils et dépôt (étape 0.4)

Dans le terminal Ubuntu :

```bash
sudo apt update && sudo apt install -y git curl build-essential python3-dev
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
(type -p wget >/dev/null || sudo apt install -y wget) && sudo mkdir -p -m 755 /etc/apt/keyrings \
  && wget -qO- https://cli.github.com/packages/githubcli-archive-keyring.gpg | sudo tee /etc/apt/keyrings/githubcli-archive-keyring.gpg >/dev/null \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" | sudo tee /etc/apt/sources.list.d/github-cli.list >/dev/null \
  && sudo apt update && sudo apt install -y gh
gh auth login
git config --global user.name "Mohamed Diawara"
git config --global user.email "<adresse rattachée au compte GitHub>"
cd ~ && gh repo clone Mehdy03055/dreamengine && cd dreamengine
```

**Le dépôt doit être dans `~` (le disque Linux de WSL), jamais sous `/mnt/c`.** Les dizaines de milliers de fichiers `.npz` de la collecte seraient beaucoup plus lents à lire et écrire à travers le disque Windows.

## D. Ubuntu : vérifications et banc d'essai (étapes 0.2, 0.3 et 0.5)

```bash
bash scripts/semaine0/verif_wsl.sh
```

Le script :

1. relève le système, la RAM vue par WSL, le disque libre, le GPU et les outils ;
2. ouvre une fenêtre Pygame pendant 3 secondes (test de WSLg, nécessaire pour `dream human`) ;
3. installe PyTorch dans un environnement temporaire géré par `uv` (le dépôt n'est pas modifié) ;
4. mesure le débit d'entraînement du U-Net de référence pour des batchs de 32 à 256, la VRAM consommée et la durée de 100 000 pas ;
5. mesure la vitesse d'inférence (batch 1, 3 pas d'Euler), avec puis sans `torch.compile`.

Pendant le banc d'essai, surveiller la température dans un second terminal : `nvidia-smi -l 5`.

**Transmettre à Claude** le fichier `runs/semaine0/rapport_wsl.txt` et la sortie PowerShell de l'étape A. Claude en tire le tableau « VRAM → batch / canaux » et les décisions de la semaine 0 dans `docs/DECISIONS.md`.

---

## Si quelque chose bloque

| Symptôme | Cause probable | Action |
|---|---|---|
| `nvidia-smi` introuvable dans WSL | Pilote Windows trop ancien ou WSL1 | Mettre à jour le pilote NVIDIA ; `wsl -l -v` doit afficher la version 2 |
| `device : cpu` dans le banc d'essai alors que `nvidia-smi` fonctionne | Pilote antérieur à 580 (PyTorch CUDA 13) | Mettre à jour le pilote |
| La fenêtre Pygame ne s'ouvre pas | WSLg absent ou cassé | `wsl --update` dans PowerShell. Sinon, repli prévu par le plan : `dream human` en Python Windows natif |
| `torch.compile` échoue (`Python.h: No such file or directory`) | En-têtes de Python ou compilateur C absents | `sudo apt install -y build-essential python3-dev`, puis relancer |
| Mémoire GPU insuffisante dès le batch 32 | Autre programme sur le GPU | Fermer jeux et navigateurs, relancer |
