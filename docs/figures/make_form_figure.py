"""
Figure de tete du README : la forme lue a chaque sortie, et ce qu'elle vaut.

A gauche, l'athlete de reference, recalcule en une seconde depuis les seances.
A droite, la cohorte : lue dans `cohort_form.parquet` (`python -m src.cli form
--cohorte`), jamais recalculee, pour montrer exactement les chiffres du journal.

    python docs/figures/make_form_figure.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from make_figures import RACINE, SORTIE, THEMES, lire, plt

from src.cli import COHORT_FORM_FILE
from src.evaluation.form import summarise_placebos
from src.layer_b_twin.form import read_form, rides_from_sessions


def tracer(reading, pairs: pd.DataFrame, theme: str):
    c = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.3), dpi=200, width_ratios=[1.9, 1])
    fig.patch.set_facecolor(c["fond"])

    r = reading.rides
    # Chaque sortie ramenee a la meme FC et a la meme duree : la forme plus son ecart.
    adjusted = r["form_w"] * np.exp(r["gap_pct"] / 100)
    ax.scatter(r["time"], adjusted, s=9, color=c["neutre"], alpha=0.55, linewidths=0, zorder=1)
    ax.fill_between(r["time"], r["form_low_w"], r["form_high_w"], color=c["aide"], alpha=0.22,
                    linewidth=0, zorder=2)
    ax.plot(r["time"], r["form_w"], color=c["aide"], lw=2.2, zorder=3)
    ax.set_ylim(130, 330)
    ax.set_ylabel(f"Watts for 1 h at {reading.hr_ref:.0f} bpm", color=c["texte2"], fontsize=9)
    ax.set_title("One athlete: every ride (dots) updates the form (line)", loc="left",
                 color=c["texte"], fontsize=10)

    on = pairs.query("mode == 'online' and a == 'twin' and b == 'static'")
    counts = on[on["skill"] > 0].groupby("draw").size()
    placebo = counts.drop(-1).to_numpy()
    n, row = on["uuid"].nunique(), summarise_placebos(pairs).set_index("b").loc["static"]
    assert counts[-1] == row["gain>0"] and placebo.max() == row["placebo_gain_max"]
    bx.bar(0, counts[-1], width=0.55, color=c["aide"], zorder=2)
    bx.bar(1, placebo.max(), width=0.55, color=c["neutre"], zorder=2)
    bx.text(0, counts[-1] + 1.2, f"{counts[-1]}", ha="center", color=c["texte"], fontsize=15,
            fontweight="bold")
    bx.text(1, placebo.max() + 1.2, f"{placebo.max()}", ha="center", color=c["texte"],
            fontsize=15, fontweight="bold")
    bx.set_xticks([0, 1], ["real rides", f"rides shuffled\n(highest of {placebo.size} draws)"])
    bx.set_ylim(0, n + 3)
    bx.set_title(f"Athletes, out of {n}, for whom\nfollowing form predicts better", loc="left",
                 color=c["texte"], fontsize=10)

    for a in (ax, bx):
        a.set_facecolor(c["fond"])
        a.grid(axis="y", color=c["grille"], lw=0.8, zorder=0)
        a.tick_params(colors=c["texte2"], length=0, labelsize=9)
        for side in a.spines.values():
            side.set_visible(False)
    fig.text(0.075, 0.94, "Form can be read from every ride, not only from rare maximal efforts",
             color=c["texte"], fontsize=13, fontweight="bold", ha="left")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.79, bottom=0.13, wspace=0.16)
    path = SORTIE / f"form_{theme}.png"
    fig.savefig(path, facecolor=c["fond"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    lecture = read_form(rides_from_sessions(lire("sessions.parquet")))
    table = lire(COHORT_FORM_FILE)
    for nom in THEMES:
        print(tracer(lecture, table, nom).relative_to(RACINE))
