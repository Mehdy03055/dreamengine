"""Affiche les courbes d'apprentissage de l'agent enregistrées dans TensorBoard, sous forme de tableau.

Usage : uv run python scripts/semaine3/lire_tensorboard.py runs/snake/agent [--depuis 10000] [--pas 250]
"""

import argparse
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

COLONNES = ("points_par_trajectoire", "fins_par_trajectoire", "entropie", "norme_gradient", "perte_critique", "valeur")

parser = argparse.ArgumentParser()
parser.add_argument("dossier", type=Path)
parser.add_argument("--depuis", type=int, default=0)
parser.add_argument("--pas", type=int, default=250)
args = parser.parse_args()

e = EventAccumulator(str(args.dossier / "tensorboard"), size_guidance={"scalars": 0})
e.Reload()
presentes = set(e.Tags()["scalars"])
series = {c: {s.step: s.value for s in e.Scalars(f"agent/{c}")} if f"agent/{c}" in presentes else {} for c in COLONNES}
print("maj     " + "  ".join(f"{c[:14]:>14}" for c in COLONNES))
for step in sorted(series["points_par_trajectoire"]):
    if step >= args.depuis and step % args.pas == 0:
        print(f"{step:<7} " + "  ".join(f"{series[c].get(step, float('nan')):>14.3f}" for c in COLONNES))
