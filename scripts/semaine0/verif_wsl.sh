#!/usr/bin/env bash
# Semaine 0 : vérifications à lancer dans WSL2 Ubuntu, depuis la racine du dépôt.
#   bash scripts/semaine0/verif_wsl.sh
# Le rapport complet est écrit dans runs/semaine0/rapport_wsl.txt (ignoré par git) :
# c'est ce fichier qu'il faut transmettre à Claude pour remplir docs/DECISIONS.md.

set -u
cd "$(dirname "$0")/../.."
mkdir -p runs/semaine0
RAPPORT=runs/semaine0/rapport_wsl.txt

section() { printf '\n== %s ==\n' "$1"; }

{
  echo "Rapport semaine 0 : $(date -Iseconds)"

  section "Système"
  grep PRETTY_NAME /etc/os-release
  uname -r
  echo "Cœurs logiques : $(nproc)"
  free -h
  echo "Disque libre (dossier du dépôt) :"
  df -h . | tail -1
  case "$(pwd)" in
    /mnt/*) echo "ATTENTION : dépôt sous /mnt (disque Windows). Le cloner dans ~ (beaucoup plus rapide)." ;;
  esac

  section "GPU (étape 0.2)"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi
    nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv
  else
    echo "nvidia-smi introuvable : le GPU n'est pas visible depuis WSL."
  fi

  section "WSLg (étape 0.3)"
  echo "DISPLAY=${DISPLAY:-<vide>}  WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-<vide>}"
  [ -d /mnt/wslg ] && echo "/mnt/wslg présent" || echo "/mnt/wslg absent : WSLg indisponible"

  section "Outils (étape 0.4)"
  for outil in uv git gh python3; do
    printf '%-8s ' "$outil"
    if command -v "$outil" >/dev/null; then "$outil" --version 2>&1 | head -1; else echo "absent"; fi
  done
  echo "git user.name=$(git config user.name)  user.email=$(git config user.email)"
} 2>&1 | tee "$RAPPORT"

if ! command -v uv >/dev/null; then
  echo -e "\nuv est absent : l'installer (voir docs/SEMAINE0.md) puis relancer ce script." | tee -a "$RAPPORT"
  exit 1
fi

{
  section "Fenêtre Pygame (étape 0.3)"
  uv run --quiet scripts/semaine0/test_pygame.py

  section "PyTorch, CUDA et banc d'essai (étapes 0.2 et 0.5)"
  uv run --quiet scripts/semaine0/bench_gpu.py

  section "torch.compile"
  uv run --quiet scripts/semaine0/bench_gpu.py --compile
} 2>&1 | tee -a "$RAPPORT"

echo -e "\nRapport écrit dans $RAPPORT"
