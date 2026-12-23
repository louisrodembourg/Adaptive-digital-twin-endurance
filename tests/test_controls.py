"""
Controles negatifs du resultat principal.

Un maximum glissant monte quand on roule plus souvent, sans que la forme
bouge. Ces tests verrouillent ce que les placebos detruisent, ce qu'ils
gardent, et le fait qu'ils demasquent un athlete fabrique pour les tromper.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.controls import (
    PLACEBOS,
    format_controls,
    frozen_load_predictor,
    make_placebo,
    run_cohort_controls,
    run_controls,
    summarise_cohort_controls,
    summarise_controls,
)
from src.evaluation.report import banister_predictor

DEMO = Path(__file__).resolve().parents[1] / "demo" / "processed"


def _athlete_sans_effet(seed=0, years=4):
    """
    Forme strictement constante ; seule la FREQUENCE des sorties est saisonniere.

    La puissance de chaque sortie est un tirage independant de la charge : tout
    ce qu'un modele de charge « predit » ici est de l'arithmetique de maximum.
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range("2016-01-01", periods=365 * years, freq="D")
    p_ride = 0.48 + 0.42 * np.sin(2 * np.pi * np.arange(len(days)) / 365.0)
    rides = rng.random(len(days)) < p_ride
    load = np.where(rides, rng.gamma(9.0, 9.0, len(days)), 0.0)
    daily = pd.DataFrame({"date": days, "trimp": load, "trimp_run": 0.0,
                          "trimp_bike": load, "trimp_other": 0.0})
    power = pd.DataFrame({"date": days[rides], "pi": rng.normal(220.0, 25.0, rides.sum())})
    return power, daily


@pytest.mark.parametrize("kind", PLACEBOS)
def test_un_placebo_garde_les_valeurs_et_change_leur_place(kind):
    values = np.arange(100, dtype=float)
    placebo = make_placebo(values, kind, np.random.default_rng(0))
    assert sorted(placebo) == sorted(values)
    assert not np.array_equal(placebo, values)


def test_le_decalage_n_est_jamais_assez_court_pour_garder_l_alignement():
    values = np.arange(100, dtype=float)
    rng = np.random.default_rng(0)
    shifts = {int(make_placebo(values, "decalage", rng).argmin()) for _ in range(500)}
    assert min(shifts) >= 10 and max(shifts) <= 90


def test_un_placebo_inconnu_est_refuse():
    with pytest.raises(ValueError, match="Placebo inconnu"):
        make_placebo(np.arange(5.0), "melange", np.random.default_rng(0))


def test_la_charge_gelee_ne_lit_pas_la_charge_a_venir():
    _, daily = _athlete_sans_effet()
    train, future = daily["date"][:500], daily["date"][500:528]
    y = np.random.default_rng(1).normal(200.0, 5.0, 500)
    other = daily.copy()
    other.loc[500:, "trimp_bike"] = 999.0

    frozen = [frozen_load_predictor(d, "trimp_bike")(train, y, future) for d in (daily, other)]
    assert frozen[0] == pytest.approx(frozen[1])

    # Le temoin : la variante publiee, elle, la lit.
    plain = [banister_predictor(d, load_columns=("trimp_bike",))(train, y, future)
             for d in (daily, other)]
    assert not np.allclose(plain[0], plain[1])


def test_les_placebos_demasquent_un_effet_de_pure_arithmetique():
    """Le modele « gagne » chez un athlete dont la forme ne bouge jamais."""
    power, daily = _athlete_sans_effet(seed=2)
    table = run_controls(power, daily, n_placebos=15, n_boot_placebo=200)
    measured = table[table["controle"] == "mesure"].iloc[0]
    assert measured["ci_low"] > 0          # « detecte », a tort

    summary = summarise_controls(table).set_index("placebo")
    assert summary.loc["permutation", "part_detectes"] > 0.3
    assert summary.loc["permutation", "p_placebo"] > 0.05
    assert "permutation" in format_controls(table, summary.reset_index())


def test_la_mesure_est_exactement_celle_qui_est_publiee():
    """Si ce module et `cli evaluate` divergeaient, il controlerait autre chose."""
    sessions = pd.read_parquet(DEMO / "sessions.parquet")
    daily = pd.read_parquet(DEMO / "daily_load.parquet")
    bike = sessions[sessions["sport"].str.lower().str.startswith(("bike", "virtualride"))]
    measured = run_controls(bike, daily, value_column="cp20_w", n_placebos=0).iloc[0]

    ablation = pd.read_parquet(DEMO / "evaluation_ablation.parquet")
    published = ablation[(ablation["cible"] == "velo")
                         & (ablation["reference"] == "moyenne")].iloc[0]
    for key in ("skill", "ci_low", "ci_high"):
        assert measured[key] == pytest.approx(published[key], abs=1e-9)


def test_trop_peu_d_historique_ne_rend_rien():
    power, daily = _athlete_sans_effet()
    table = run_controls(power.head(20), daily.head(60))
    assert table.empty
    assert summarise_controls(table).empty
    assert "trop court" in format_controls(table, pd.DataFrame())


def test_la_cohorte_placebo_se_compte_tirage_par_tirage():
    rows = [("mesure", 0, u, s, lo) for u, s, lo in
            (("a", 0.3, 0.1), ("b", 0.2, 0.05), ("c", -0.1, -0.3))]
    for i, detected in enumerate((0, 1, 2)):
        for k, u in enumerate("abc"):
            lo = 0.1 if k < detected else -0.1
            rows += [(kind, i, u, 0.2 if k < detected else -0.2, lo) for kind in PLACEBOS]
    table = pd.DataFrame(rows, columns=["controle", "tirage", "uuid", "skill", "ci_low"])
    table["ci_high"] = table["ci_low"] + 0.25
    row = summarise_cohort_controls(table).set_index(["placebo", "compte"]).loc[
        ("permutation", "detecte")]
    assert (row["mesure"], row["athletes"], row["placebo_median"]) == (2, 3, 1)
    assert row["p_placebo"] == pytest.approx(2 / 4)      # un seul tirage atteint 2


def test_un_athlete_illisible_n_emporte_pas_la_cohorte():
    from src.evaluation.cohort import AthleteFrames

    broken = AthleteFrames("x", pd.DataFrame(), pd.DataFrame(), "trimp_points")
    assert run_cohort_controls([broken], n_placebos=1).empty
    assert summarise_cohort_controls(pd.DataFrame()).empty


def test_l_instantane_controle_bien_la_cohorte_publiee():
    """Les placebos ne valent que s'ils portent sur les memes 61 resultats."""
    controls = pd.read_parquet(DEMO / "cohort_controls.parquet")
    published = pd.read_parquet(DEMO / "cohort_replication.parquet")
    published = published[published["reference"] == "moyenne"].set_index("uuid").sort_index()
    measured = controls[controls["controle"] == "mesure"].set_index("uuid").sort_index()
    assert list(measured.index) == list(published.index)
    for key in ("skill", "ci_low", "ci_high"):
        assert measured[key].to_numpy() == pytest.approx(published[key].to_numpy(), abs=1e-9)

    # Ce que le README affirme.
    summary = summarise_cohort_controls(controls).set_index(["placebo", "compte"])
    for kind, detected in (("permutation", 3), ("decalage", 5)):
        assert summary.loc[(kind, "detecte"), "mesure"] == 23
        assert summary.loc[(kind, "detecte"), "placebo_median"] == detected
        assert summary.loc[(kind, "contre"), ["mesure", "placebo_median"]].tolist() == [5, 5]
