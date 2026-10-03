"""Rapport de dérive : `runs/<jeu>/world_model/drift.md`, courbes, planche d'images et GIF vrai | rêve."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from dreamengine.config import Config  # noqa: E402
from dreamengine.human import save_gif  # noqa: E402

# Palette catégorielle validée (outil dataviz, fond clair) ; texte et grille en tons neutres.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
FOND, TEXTE, TEXTE_2, GRILLE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PAS_TABLE = (1, 10, 50, 100, 200)


def _style(ax, titre: str, ylabel: str) -> None:
    ax.set_facecolor(FOND)
    ax.set_title(titre, color=TEXTE, fontsize=11, loc="left")
    ax.set_xlabel("pas de rêve", color=TEXTE_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXTE_2, fontsize=9)
    ax.grid(True, color=GRILLE, linewidth=0.8)
    ax.tick_params(colors=TEXTE_2, labelsize=8)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(GRILLE)


def _courbe(ax, valeurs, couleur, etiquette) -> tuple[float, float] | None:
    """Trace une courbe ; renvoie la position de son dernier point (pour l'étiquette directe)."""
    y = np.array([np.nan if v is None else v for v in valeurs], dtype=float)
    x = np.arange(1, len(y) + 1)
    ax.plot(x, y, color=couleur, linewidth=2, label=etiquette)
    fin = np.flatnonzero(~np.isnan(y))
    return (x[fin[-1]], y[fin[-1]]) if len(fin) else None


def _etiquettes(ax, bouts: list[tuple[tuple[float, float], str]]) -> None:
    """Étiquettes directes au bout des courbes, écartées verticalement pour ne jamais se chevaucher."""
    bas, haut = ax.get_ylim()
    ecart = 0.07 * (haut - bas)
    precedent = -np.inf
    for (x, y), texte in sorted(bouts, key=lambda b: b[0][1]):
        y_txt = max(y, precedent + ecart)
        ax.annotate(texte, (x, y), xytext=(x, y_txt), textcoords="data", color=TEXTE_2, fontsize=8, va="center",
                    xycoords="data", annotation_clip=False)  # fmt: skip
        precedent = y_txt


def plot_curves(synthese: dict[str, Any], cfg: Config, path: Path) -> None:
    """Trois petits graphiques côte à côte, un par mesure (jamais deux échelles sur un même axe)."""
    niveaux = synthese["niveaux"]
    a_structure = next(iter(niveaux.values()))["courbes"]["valide"] is not None
    panneaux = [("valide", "Images structurellement valides", "part")] if a_structure else []
    panneaux += [
        ("palette", "Écart à la palette du jeu", "écart moyen"),
        ("mse", "Erreur au vrai jeu, avant la 1re récompense", "MSE"),
    ]
    fig, axes = plt.subplots(1, len(panneaux), figsize=(4.6 * len(panneaux), 3.4), facecolor=FOND)
    for ax, (cle, titre, ylabel) in zip(np.atleast_1d(axes), panneaux, strict=True):
        _style(ax, titre, ylabel)
        bouts = []
        for i, (niveau, r) in enumerate(niveaux.items()):
            etiquette = f"bruit {float(niveau):.2f}"
            bout = _courbe(ax, r["courbes"][cle], SERIES[i % len(SERIES)], etiquette)
            if bout is not None:
                bouts.append((bout, f"  {etiquette}"))
        if cle == "valide":
            ax.axhline(cfg.drift.min_validity, color=TEXTE_2, linewidth=1, linestyle="--")
            ax.annotate(f"seuil {cfg.drift.min_validity:.0%}", (1, cfg.drift.min_validity), xytext=(2, 3),
                        textcoords="offset points", color=TEXTE_2, fontsize=8)  # fmt: skip
            ax.set_ylim(-0.02, 1.05)
        _etiquettes(ax, bouts)
    poignees, noms = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(poignees, noms, frameon=False, fontsize=9, labelcolor=TEXTE_2, loc="upper center", ncol=len(noms))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=120, facecolor=FOND)
    plt.close(fig)


# Rampe séquentielle bleue (outil dataviz) : du plus clair (rare) au plus foncé (fréquent).
RAMPE_BLEUE = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def plot_hasard(hasard: dict[str, Any], path: Path) -> None:
    """Deux cartes côte à côte, même échelle : où le vrai jeu et le rêve placent l'élément aléatoire."""
    from matplotlib.colors import LinearSegmentedColormap

    h, w = hasard["grille"]
    cartes = [np.array(hasard[k], dtype=float).reshape(h, w) for k in ("vrai", "reve")]
    cartes = [c / c.sum() for c in cartes]
    vmax = max(c.max() for c in cartes)
    cmap = LinearSegmentedColormap.from_list("bleu", RAMPE_BLEUE)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), facecolor=FOND)
    for ax, carte, titre in zip(axes, cartes, ("Vrai jeu", "Rêve"), strict=True):
        image = ax.imshow(carte, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(titre, color=TEXTE, fontsize=11, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for cote in ax.spines.values():
            cote.set_color(GRILLE)
    barre = fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    barre.set_label("part des tirages", color=TEXTE_2, fontsize=9)
    barre.ax.tick_params(colors=TEXTE_2, labelsize=8)
    fig.savefig(path, dpi=120, facecolor=FOND, bbox_inches="tight")
    plt.close(fig)


def planche(vrai: np.ndarray, reve: np.ndarray, path: Path, n: int = 4) -> None:
    """Pour n rollouts : vraie image au-dessus, image rêvée en dessous, à plusieurs pas."""
    horizon = reve.shape[1]
    pas = sorted({p for p in PAS_TABLE if p <= horizon} | {horizon})
    sep = 4
    lignes = []
    for k in range(min(n, len(reve))):
        cellules = [np.concatenate([vrai[k, p - 1], np.full((2, 64, 3), 255, np.uint8), reve[k, p - 1]]) for p in pas]
        ligne = np.concatenate(sum(([c, np.full((130, sep, 3), 255, np.uint8)] for c in cellules), [])[:-1], axis=1)
        lignes += [ligne, np.full((sep * 2, ligne.shape[1], 3), 255, np.uint8)]
    img = np.concatenate(lignes[:-1])
    Image.fromarray(img).resize((img.shape[1] * 3, img.shape[0] * 3), Image.NEAREST).save(path)


def _valide(synthese: dict, cle: str, steps: int) -> float | None:
    for lg in synthese["echantillonneur"][cle]:
        if lg["steps"] == steps:
            return lg["valide"]
    return None


def _fmt(v, pct=False) -> str:
    if v is None:
        return "n/a"
    return f"{v:.0%}" if pct else f"{v:.4f}"


def write_report(synthese: dict[str, Any], w: dict, reve: np.ndarray, cfg: Config, game: str, run_dir: Path) -> Path:
    out = run_dir / "world_model"
    horizon = synthese["horizon"]
    vrai = w["frames"][:, 4 : 4 + horizon]
    plot_curves(synthese, cfg, out / "drift.png")
    planche(vrai, reve, out / "drift_planche.png")
    cote_a_cote = np.concatenate([vrai[0], np.full((horizon, 64, 2, 3), 128, np.uint8), reve[0]], axis=2)
    save_gif(list(cote_a_cote), out / "drift_rollout.gif", fps=10)

    v, ref, d = synthese["verdict"], synthese["reference_vraies_images"], cfg.drift
    pas = sorted({p for p in PAS_TABLE if p <= horizon} | {horizon})
    lignes = [
        f"# Dérive du world model : {game}",
        "",
        f"{synthese['rollouts']} rollouts de {horizon} pas, qui rejouent les actions de vrais épisodes de "
        "validation à partir de leurs 4 premières images (§6.4). Critère de cohérence (D-025) : au moins "
        f"{d.min_validity:.0%} d'images structurellement valides au dernier pas, et un écart à la palette au "
        f"dernier pas au plus {d.max_palette_ratio:g} fois celui du pas 1 (plancher {d.palette_floor:g}).",
        "",
        f"**Verdict : {'cohérent' if v['coherent'] else 'pas encore cohérent'} sur {horizon} pas** "
        f"(passes : {synthese['sampling_steps']}, {synthese['event_steps']} après un événement ; bruit de contexte : "
        f"{synthese['ctx_noise']}). Validité au dernier pas : "
        f"{_fmt(v['validite_finale'], True)} ; écart à la palette : {_fmt(v['palette_finale'])} "
        f"(seuil {_fmt(v['seuil_palette'])}).",
        "",
        f"Erreur à 1 pas sur la validation : MSE {synthese['un_pas']['mse']:.5f}, "
        f"SSIM {synthese['un_pas']['ssim']:.3f}. Vraies images : écart à la palette "
        f"{_fmt(ref['palette'])}, validité {_fmt(ref['valide'], True)}.",
        "",
        "## Réglage de l'échantillonneur (passes adaptatives, D-034)",
        "",
        "Une image ordinaire est générée avec peu de passes ; quand le modèle récompense/fin voit un point "
        "marqué, l'image est regénérée avec plus de passes, car c'est là que le jeu tire du hasard (nouvelle "
        "pomme). Chaque nombre de passes est jugé sur la part d'images structurellement valides qu'il produit, "
        f"à partir de vraies images (objectif : {d.min_base_validity:.0%} et {d.min_event_validity:.0%}).",
        "",
        "| Passes | Images ordinaires valides | Images après un événement rare valides |",
        "|---|---|---|",
        *[
            f"| {n} | {_fmt(_valide(synthese, 'ordinaire', n), True)} | "
            f"{_fmt(_valide(synthese, 'evenement', n), True)} |"
            for n in sorted({lg["steps"] for k in ("ordinaire", "evenement") for lg in synthese["echantillonneur"][k]})
        ],
        "",
        f"**Retenu : {synthese['sampling_steps']} passes, {synthese['event_steps']} après un événement rare, soit "
        f"{synthese['echantillonneur']['fps']:.0f} images/s en jeu** (modèle récompense/fin compris ; "
        f"{d.min_fps:g} visées).",
        "",
        "## Dérive sur les rollouts",
        "",
        "![Courbes de dérive](drift.png)",
        "",
        "## Valeurs par niveau de bruit de contexte",
        "",
        "| Bruit | Mesure | " + " | ".join(f"pas {p}" for p in pas) + " |",
        "|---|---|" + "---|" * len(pas),
    ]
    for niveau, r in synthese["niveaux"].items():
        c = r["courbes"]
        mesures = [("validité", c["valide"], True), ("écart palette", c["palette"], False)]
        mesures += [("MSE avant 1re récompense", c["mse"], False), ("SSIM avant 1re récompense", c["ssim"], False)]
        for nom, courbe, pct in mesures:
            if courbe is not None:
                lignes.append(f"| {niveau} | {nom} | " + " | ".join(_fmt(courbe[p - 1], pct) for p in pas) + " |")
    lignes += [
        "",
        "La MSE et le SSIM ne sont calculés que jusqu'à la première récompense non nulle de chaque rollout : "
        "après, le vrai jeu redevient aléatoire (nouvelle pomme) et l'écart n'est plus une erreur (D-025). "
        "« n/a » : plus aucun rollout sans récompense à ce pas.",
        "",
        "## Images",
        "",
        f"Vraie image au-dessus, image rêvée en dessous, aux pas {', '.join(map(str, pas))} :",
        "",
        "![Planche vrai / rêve](drift_planche.png)",
        "",
        "Rollout complet, vrai jeu à gauche et rêve à droite : [drift_rollout.gif](drift_rollout.gif).",
    ]
    hasard = synthese.get("hasard")
    if hasard:
        plot_hasard(hasard, out / "drift_hasard.png")
        meme = hasard["p_valeur"] >= 0.05
        lignes += [
            "",
            "## Le hasard du rêve (D-035)",
            "",
            f"Sur {hasard['tirages']} contextes de validation pris juste après un point marqué, on compare la case "
            "où le vrai jeu a placé l'élément aléatoire (la nouvelle pomme) et celle où le rêve le place, à partir "
            "des mêmes images. Les cases sont regroupées en 16 zones de l'écran ; l'écart est la distance de "
            "variation totale entre les deux répartitions (0 : identiques, 1 : disjointes), et la p-valeur vient "
            f"d'un test de permutation ({cfg.drift.permutations} permutations).",
            "",
            "| Tirages comparés | Illisibles | Écart entre répartitions | p-valeur |",
            "|---|---|---|---|",
            f"| {hasard['tirages']} | {hasard['illisibles']} | {hasard['ecart']:.3f} | {hasard['p_valeur']:.3f} |",
            "",
            "**Conclusion :** "
            + (
                "aucune différence détectable entre les tirages du rêve et ceux du vrai jeu (p ≥ 0,05)."
                if meme
                else "le rêve ne place pas l'élément aléatoire comme le vrai jeu (p < 0,05) : un agent entraîné "
                "dans le rêve pourrait apprendre une préférence qui n'existe pas dans le vrai jeu."
            ),
            "",
            "![Répartition des tirages, vrai jeu et rêve](drift_hasard.png)",
        ]
    reward_end = run_dir / "reward_end" / "reward_end.json"
    if reward_end.exists():
        m = json.loads(reward_end.read_text())
        lignes += [
            "",
            "## Modèle récompense/fin (F1 sur la validation)",
            "",
            "| Récompense +1 | Récompense −1 | Fin de partie | Transitions |",
            "|---|---|---|---|",
            f"| {_fmt(m['f1_recompense_pos'])} | {_fmt(m['f1_recompense_neg'])} | {_fmt(m['f1_fin'])} | "
            f"{m['transitions']:,} |",
        ]
    chemin = out / "drift.md"
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return chemin
