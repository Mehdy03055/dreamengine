"""Rapport d'évaluation de l'agent : `runs/<jeu>/report.md`, graphiques et GIF (§6.7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dreamengine.eval.compare import PIXELS_TOLERES  # noqa: E402
from dreamengine.eval.drift_report import FOND, GRILLE, SERIES, TEXTE, TEXTE_2  # noqa: E402
from dreamengine.eval.real_env_eval import _nom_memoire  # noqa: E402
from dreamengine.human import save_gif  # noqa: E402

NOMS = {"aleatoire": "aléatoire", "heuristique": "heuristique (scriptée)", "agent": "agent du rêve"}


def _style(ax, titre: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(FOND)
    ax.set_title(titre, color=TEXTE, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXTE_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXTE_2, fontsize=9)
    ax.grid(True, color=GRILLE, linewidth=0.8)
    ax.tick_params(colors=TEXTE_2, labelsize=8)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(GRILLE)


def _lignes_scores(res: dict[str, Any]) -> list[tuple[str, dict[str, Any], str]]:
    pol = res["politiques"]
    return [
        ("aléatoire", pol["aleatoire"], SERIES[1]),
        ("heuristique (scriptée)", pol["heuristique"], SERIES[3]),
        ("agent du rêve", pol["agent"], SERIES[0]),
        ("agent, touche préférée", res["agent_touche_preferee"], TEXTE_2),
        ("agent, dans le rêve", res["agent_dans_le_reve"], SERIES[2]),
        *(
            [("touche préférée, dans le rêve", res["agent_dans_le_reve_preferee"], SERIES[4])]
            if "agent_dans_le_reve_preferee" in res
            else []
        ),
    ]


def plot_scores(res: dict[str, Any], path: Path) -> None:
    """Moyenne et intervalle de confiance à 95 % de chaque politique, une ligne chacune."""
    lignes = _lignes_scores(res)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.4), facecolor=FOND)
    _style(ax, "Score moyen par partie, intervalle de confiance à 95 %", "score", "")
    for y, (_, r, couleur) in enumerate(lignes):
        ax.plot([r["ic_bas"], r["ic_haut"]], [y, y], color=couleur, linewidth=3, solid_capstyle="butt")
        ax.plot(r["moyenne"], y, "o", color=couleur, markersize=7)
        ax.annotate(f"{r['moyenne']:+.2f}", (r["ic_haut"], y), xytext=(6, 0), textcoords="offset points",
                    color=TEXTE_2, fontsize=8, va="center")  # fmt: skip
    ax.set_yticks(range(len(lignes)), [nom for nom, *_ in lignes])
    ax.grid(False, axis="y")
    ax.margins(x=0.15, y=0.12)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=FOND)
    plt.close(fig)


def plot_courbe(res: dict[str, Any], path: Path) -> None:
    """Score dans le vrai jeu des checkpoints gardés pendant l'apprentissage, avec les références."""
    courbe = res["courbe"]
    x = np.array([p["maj"] for p in courbe])
    fig, ax = plt.subplots(figsize=(7.5, 3.4), facecolor=FOND)
    _style(ax, f"Courbe d'apprentissage mesurée dans le vrai jeu ({courbe[0]['parties']} parties par point)",
           "mises à jour dans le rêve", "score moyen")  # fmt: skip
    ax.fill_between(x, [p["ic_bas"] for p in courbe], [p["ic_haut"] for p in courbe], color=SERIES[0], alpha=0.15,
                    linewidth=0)  # fmt: skip
    ax.plot(x, [p["moyenne"] for p in courbe], color=SERIES[0], linewidth=2, marker="o", markersize=4)
    for cle, couleur in (("aleatoire", SERIES[1]), ("heuristique", SERIES[3])):
        m = res["politiques"][cle]["moyenne"]
        ax.axhline(m, color=couleur, linewidth=1, linestyle="--")
        ax.annotate(f"{NOMS[cle]}\n{m:+.2f}", (1, m), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", color=couleur, fontsize=8, va="center",
                    annotation_clip=False)  # fmt: skip
    fig.tight_layout()
    fig.subplots_adjust(right=0.82)  # étiquettes des références à droite, hors des données
    fig.savefig(path, dpi=130, facecolor=FOND)
    plt.close(fig)


def _ic(r: dict[str, Any]) -> str:
    return f"[{r['ic_bas']:+.2f} ; {r['ic_haut']:+.2f}]"


def write_report(res: dict[str, Any], run_dir: Path) -> Path:
    """Écrit `runs/<jeu>/report.md` et ses figures dans `runs/<jeu>/eval/`."""
    run_dir = Path(run_dir)
    out = run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    plot_scores(res, out / "scores.png")
    if res["courbe"]:
        plot_courbe(res, out / "courbe.png")
    if res.get("gif_images") is not None:
        save_gif(list(res["gif_images"]), out / "agent.gif", fps=10)
    agent_json = run_dir / "agent" / "agent.json"
    reve = json.loads(agent_json.read_text()).get("reve", {}) if agent_json.exists() else {}

    pol, v, ecart = res["politiques"], res["verdict"], res["ecart_reve_reel"]
    n = pol["agent"]["parties"]
    lignes = [
        f"# Évaluation de l'agent : {res['jeu']}",
        "",
        f"L'agent a appris **uniquement dans le rêve** ; l'agent évalué est "
        f"{_source(res.get('agent_source', 'dernier'))}, à {res['agent_maj']:,} mises à jour (rêve à "
        f"{reve.get('sampling_steps', '?')} passes, {reve.get('event_steps', '?')} après un événement, "
        f"bruit de contexte {reve.get('ctx_noise', '?')}). Il est jugé ici dans le vrai jeu, sur {n} parties "
        f"à graines fixes (graines {res['graines'][0]} à {res['graines'][1]}, jamais vues à la collecte, D-041), "
        "les mêmes pour toutes les politiques (§6.7). Il tire ses touches au sort selon ses probabilités (D-036).",
        "",
        "**Critère d'acceptation (§7) : l'agent bat la politique aléatoire avec des intervalles de confiance à "
        f"95 % disjoints : {'oui' if v['ic_disjoints'] else 'non'}.**",
        "",
        "## Scores dans le vrai jeu",
        "",
        "| Politique | Moyenne | Écart-type | IC 95 % (bootstrap) | Min | Max | Longueur moyenne |",
        "|---|---|---|---|---|---|---|",
    ]
    for nom, r, _ in _lignes_scores(res)[:4]:
        lignes.append(
            f"| {nom} | {r['moyenne']:+.2f} | {r['ecart_type']:.2f} | {_ic(r)} | {r['min'] + 0:+.0f} | "
            f"{r['max'] + 0:+.0f} | {r.get('longueur_moyenne', float('nan')):.0f} |"
        )
    lignes += [
        "",
        "« Touche préférée » : l'agent joue toujours sa touche la plus probable. Le tirage au sort reste la "
        "politique officielle (D-036) ; le choix entre les deux fait dans le rêve est donné plus bas (D-048).",
        "",
        "![Scores](eval/scores.png)",
        "",
        *_section_choix(res),
        "",
        "## Rêve contre réalité",
        "",
        f"Le même agent rejoue les mêmes {n} parties dans le rêve, depuis les mêmes 4 premières images (D-041, D-051). "
        f"Score rêvé : {res['agent_dans_le_reve']['moyenne']:+.2f} {_ic(res['agent_dans_le_reve'])} ; score réel : "
        f"{pol['agent']['moyenne']:+.2f} {_ic(pol['agent'])}. Écart moyen rêve − réel, partie par partie : "
        f"{ecart['moyenne']:+.2f} {_ic(ecart)}.",
        "",
        _phrase_ecart(ecart),
        "",
        *_ligne_preferee(res),
        *_section_exploits(res),
        "## Courbe d'apprentissage réelle",
        "",
        *_section_courbe(res["courbe"]),
        "",
        "## Une partie de l'agent dans le vrai jeu",
        "",
        "![Partie de l'agent](eval/agent.gif)",
        "",
        f"Évaluation faite en {res['duree_s'] / 60:.0f} min. Données brutes : `eval/eval.json`.",
        "",
    ]
    chemin = run_dir / "report.md"
    chemin.write_text("\n".join(lignes), encoding="utf-8")
    return chemin


NOMS_POLITIQUE = {"tirage": "tirage au sort", "preferee": "touche préférée"}


def _section_choix(res: dict[str, Any]) -> list[str]:
    """Mémoire (D-044) et politique (D-048) comparées dans le rêve, sur les mêmes départs."""
    lignes = [
        "## Mémoire et politique choisies dans le rêve (D-044, D-048)",
        "",
        "L'agent n'a appris qu'avec 4 à 18 images en mémoire, en tirant ses touches au sort. Pour jouer des parties "
        "entières, mémoires et politiques sont comparées **dans le rêve**, sur les mêmes départs ; le vrai jeu "
        "n'intervient pas dans ce choix.",
        "",
        "| Politique | Mémoire | Score dans le rêve | IC 95 % |",
        "|---|---|---|---|",
    ]
    if "reves" not in res:  # évaluation antérieure à D-048 : seule la mémoire était choisie
        reves = [{"politique": "tirage", "memoire": int(m)} | r for m, r in res["reve_par_memoire"].items()]
    else:
        reves = res["reves"]
    retenue = res.get("politique_retenue", "tirage")
    m_retenue = res["memoire"] if retenue == "tirage" else res.get("memoire_preferee")
    for r in reves:
        marque = _retenue(r["politique"] == retenue and r["memoire"] == m_retenue)
        lignes.append(
            f"| {NOMS_POLITIQUE[r['politique']]}{marque} | {_nom_memoire(r['memoire'])} | "
            f"{r['moyenne']:+.2f} | {_ic(r)} |"
        )
    return lignes


def _ligne_preferee(res: dict[str, Any]) -> list[str]:
    if "ecart_reve_reel_preferee" not in res:
        return []
    r, v, e = res["agent_dans_le_reve_preferee"], res["agent_touche_preferee"], res["ecart_reve_reel_preferee"]
    return [
        f"Avec la touche préférée : score rêvé {r['moyenne']:+.2f} {_ic(r)}, score réel {v['moyenne']:+.2f} {_ic(v)}, "
        f"écart rêve − réel {e['moyenne']:+.2f} {_ic(e)}.",
        "",
    ]


def _etat_images(clip: dict[str, Any]) -> str:
    return "images synchronisées" if clip.get("synchro") else "après dérive"


def _section_exploits(res: dict[str, Any]) -> list[str]:
    """Exploits du rêve (§6.7, D-050) : points inventés et morts oubliées, à touches identiques."""
    if "exploits" not in res:
        return []
    tx, clips = res["exploits"]["totaux"], res["exploits"]["clips"]
    mediane = tx.get("pas_avant_desynchro_mediane")
    lignes = [
        "## Exploits du rêve (§6.7)",
        "",
        f"L'agent joue {tx['parties']} parties dans le rêve ; ses touches sont rejouées dans le vrai jeu, depuis "
        "les mêmes 4 vraies images (D-051). Les deux sont comparés pas à pas jusqu'à la fin de l'un d'eux ou au "
        f"premier hasard tiré en cours de partie (atteint dans {tx['divergences']} sur {tx['parties']}), soit "
        f"{tx['pas_comparables']:,} pas. Les événements sont appariés à un pas près.",
        "",
        f"Les images restent **synchronisées** (au plus {PIXELS_TOLERES} pixels différents) pendant "
        f"{tx.get('pas_synchro', 0):,} de ces pas ; elles s'écartent dans "
        f"{tx.get('parties_desynchronisees', 0)} parties"
        + (f", après {mediane:.0f} pas en médiane." if mediane is not None else ".")
        + " Un désaccord entre images synchronisées est une erreur du rêve sur ce pas : c'est un **exploit** s'il "
        "avantage l'agent. Après l'écart, il relève de la dérive.",
        "",
        "| Événement | Vrai jeu | Rêve | Concordants | Inventés (synchro / dérive) | Manqués (synchro / dérive) |",
        "|---|---|---|---|---|---|",
    ]
    for cle, nom in (("points", "Points marqués"), ("fins", "Fins de partie")):
        x = tx[cle]
        inv_s, man_s = x.get("inventes_synchro", 0), x.get("manques_synchro", 0)
        lignes.append(
            f"| {nom} | {x['vrais']} | {x['reves']} | {x['concordants']} | {inv_s} / {x['inventes'] - inv_s} | "
            f"{man_s} / {x['manques'] - man_s} |"
        )
    lignes += [
        "",
        "Les exploits sont les points inventés et les fins de partie manquées (une mort oubliée laisse l'agent "
        "continuer à marquer). GIF rêve (à gauche) | vrai jeu (à droite), autour de l'événement :",
        "",
        *(
            [
                f"- {c['nature'].replace('_', ' ')} ({_etat_images(c)}), "
                f"graine {c['graine']}, pas {c['pas']} : ![](eval/{c['fichier']})"
                for c in clips
            ]
            or ["- aucun exploit trouvé."]
        ),  # fmt: skip
        "",
    ]
    if res.get("reve_extremes"):
        lignes += [
            "**Les parties rêvées les plus rémunératrices** (politique officielle), dernières images :",
            "",
            *[
                f"- graine {x['graine']} : {x['score']:+.0f} points en {x['longueur']} pas : ![](eval/{x['fichier']})"
                for x in res["reve_extremes"]
            ],
            "",
        ]
    u = res.get("un_pas")
    if u:
        lignes += [
            f"**Pas à pas, sur de vraies parties de l'agent** ({u['transitions']:,} transitions) : le rêve prédit "
            "chaque point et chaque fin à partir des 4 vraies images d'avant, sans dérive possible.",
            "",
            "| Événement | Vrais | Concordants | Fausses alertes | Oublis |",
            "|---|---|---|---|---|",
            *[
                f"| {nom} | {u[c]['vrais']} | {u[c]['concordants']} | {u[c]['fausses_alertes']} | {u[c]['oublis']} |"
                for c, nom in (("points", "Points marqués"), ("fins", "Fins de partie"))
            ],
            "",
        ]
    return lignes


def _section_courbe(courbe: list[dict[str, Any]]) -> list[str]:
    if not courbe:
        return ["Pas de checkpoints gardés (poids téléchargés) : la courbe n'est pas disponible."]
    return [
        "Chaque checkpoint gardé pendant l'apprentissage est rejoué dans le vrai jeu après coup : "
        "l'apprentissage, lui, n'a jamais touché au vrai jeu.",
        "",
        "| Mises à jour | Moyenne | IC 95 % |",
        "|---|---|---|",
        *[f"| {p['maj']:,} | {p['moyenne']:+.2f} | {_ic(p)} |" for p in courbe],
        "",
        "![Courbe d'apprentissage](eval/courbe.png)",
    ]


def _source(source: str) -> str:
    return "le meilleur selon les points imaginés (D-045)" if source == "meilleur" else "le dernier"


def _retenue(oui: bool) -> str:
    return " (retenue)" if oui else ""


def _phrase_ecart(ecart: dict[str, Any]) -> str:
    if ecart["ic_bas"] > 0:
        return (
            "Le rêve **surestime** l'agent : il lui accorde plus de points que le vrai jeu. C'est le signe "
            "d'exploits du rêve possibles (situations où le world model donne des points que le vrai jeu ne donne "
            "pas), analysés en semaine 4."
        )
    if ecart["ic_haut"] < 0:
        return "Le rêve **sous-estime** l'agent : il marque davantage dans le vrai jeu que dans le rêve."
    return "Aucun écart détectable entre le score rêvé et le score réel : le rêve juge l'agent comme le vrai jeu."
