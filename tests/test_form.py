"""La forme lue a chaque sortie : le filtre, l'alerte et le placebo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cli import form_trend
from src.evaluation import form as evaluation
from src.layer_b_twin.form import (
    design,
    diffuse,
    fit,
    kalman,
    keep_rides,
    level_change,
    probability_of_drop,
    read_form,
    rides_from_sessions,
)
from tests.fixtures.form_rides import make_rides


def test_une_prediction_ne_lit_ni_la_sortie_jugee_ni_les_suivantes():
    y, X, day = design(make_rides(80)[0])
    before = kalman(y, X, day, 0.1, 36.0, *diffuse(3), day[0])[0]
    changed = y.copy()
    changed[50:] += 100
    after = kalman(changed, X, day, 0.1, 36.0, *diffuse(3), day[0])[0]
    np.testing.assert_array_equal(before[:51], after[:51])
    assert abs(after[51] - before[51]) > 1


def test_le_filtre_retrouve_les_pentes_et_une_forme_fixe():
    y, X, day = design(make_rides(500, drift=0.0)[0])
    noise, drift = np.exp(fit(y, X, day))
    m = kalman(y, X, day, drift, noise, *diffuse(3), day[0])[2][-1]
    assert m[1] == pytest.approx(9, abs=1.0)
    assert np.sqrt(28 * drift) < 3          # moins de 3 % de derive en quatre semaines


def test_la_variation_de_niveau_est_calibree():
    """L'incertitude de l'ecart doit etre la bonne : ni alerte timide, ni alerte facile."""
    z = []
    for seed in range(150):
        rides, level = make_rides(120, drift=0.6, seed=seed)
        y, X, day = design(rides)
        # Le niveau vrai est connu aux jours de sortie : on choisit deux d'entre eux.
        change, variance, _ = level_change(y, X, day, 0.36, 36.0, day[-1] - day[-20], day[-1])
        z.append((change - (level[-1] - level[-20])) / np.sqrt(variance))
    assert np.mean(z) == pytest.approx(0, abs=0.25)
    assert np.std(z) == pytest.approx(1, abs=0.15)


def test_l_ecart_de_niveau_est_celui_des_deux_filtres():
    """La copie du niveau passe est affinee, le niveau actuel, lui, ne change pas."""
    y, X, day = design(make_rides(150, drift=0.4)[0])
    _, _, m = level_change(y, X, day, 0.16, 36.0, 28, day[-1])
    np.testing.assert_allclose(m[:3], kalman(y, X, day, 0.16, 36.0, *diffuse(3), day[0])[2][-1],
                               rtol=1e-6)


def test_une_chute_nette_se_voit_et_une_forme_fixe_n_alerte_pas():
    fallen = read_form(make_rides(260, drift=0.15, step=(248, -15.0))[0])
    steady = read_form(make_rides(260, drift=0.0)[0])
    assert fallen.p_drop > 0.95 and fallen.change_pct < -5
    assert 0.05 < steady.p_drop < 0.95


def test_la_lecture_s_exprime_en_watts_et_encadre_la_plupart_des_sorties():
    reading = read_form(make_rides(300, drift=0.2)[0])
    t = reading.rides
    inside = t["np_w"].between(t["low_w"], t["high_w"]).mean()
    assert 0.84 < inside < 0.95
    assert (t["form_low_w"] < t["form_w"]).all() and (t["form_w"] < t["form_high_w"]).all()
    assert reading.watts == pytest.approx(np.exp(5.30), rel=0.15)


def test_trop_peu_de_sorties_ne_donne_rien():
    assert read_form(make_rides(20)[0]) is None
    assert rides_from_sessions(pd.DataFrame()).empty


def test_les_filtres_du_protocole():
    rides = make_rides(4)[0]
    rides.loc[0, "seconds"] = 600
    rides.loc[1, "hr"] = np.nan
    rides.loc[2, "np_w"] = 900
    assert len(keep_rides(rides)) == 1


def test_probabilite_de_baisse():
    assert probability_of_drop(0.0, 4.0) == pytest.approx(0.5)
    assert probability_of_drop(-3.29, 4.0) == pytest.approx(0.95, abs=1e-3)


def test_battre_la_derniere_valeur_est_arithmetique():
    """Forme FIXE : la derniere sortie perd quand meme, son bruit est recopie."""
    y, X, day = design(make_rides(300, drift=0.0)[0])
    pairs = evaluation.score(evaluation.predict_rides(y, X, day, modes=("online",)), 500)[1]
    skill = pairs.set_index("b")["skill"]
    assert skill["static+last"] > 0.35
    assert abs(skill["static"]) < 0.05


def test_le_placebo_ne_melange_que_l_ordre():
    res = evaluation.run([("a", make_rides(200, drift=0.8)[0], pd.DataFrame())],
                         n_placebos=2, full=False)
    assert sorted(res["pairs"]["draw"].unique()) == [-1, 0, 1]
    table = evaluation.summarise_placebos(res["pairs"]).set_index("b")
    assert table.loc["static", "mediane"] > table.loc["static", "placebo_mediane"] + 0.1


def test_une_alerte_est_jugee_sur_les_sorties_suivantes():
    y, X, day = design(make_rides(300, drift=0.0, step=(200, -20.0))[0])
    a = evaluation.alerts(y, X, day)
    drops = a[a["alert"] == "baisse"]
    assert len(drops) and drops["below"].all()
    truncated = evaluation.alerts(y[:260], X[:260], day[:260])
    common = len(truncated) - 1           # le dernier pli peut perdre des sorties a juger
    pd.testing.assert_frame_equal(a.iloc[:common], truncated.iloc[:common])


def test_resume_des_alertes():
    table = pd.DataFrame({"uuid": ["a", "a", "b", "b"], "draw": -1,
                          "alert": ["baisse", "", "baisse", "hausse"],
                          "below": [True, True, False, False]})
    out = evaluation.summarise_alerts(table, n_boot=200).set_index("alerte")
    assert out.loc["baisse", "alertes"] == 2
    assert out.loc["baisse", "confirmees"] == pytest.approx(0.5)
    assert out.loc["baisse", "taux_base"] == pytest.approx(0.5)
    assert out.loc["hausse", "confirmees"] == pytest.approx(1.0)


def test_seul_un_sens_valide_sur_la_cohorte_devient_une_alerte():
    rise = read_form(make_rides(260, drift=0.15, step=(248, 15.0))[0])
    fall = read_form(make_rides(260, drift=0.15, step=(248, -15.0))[0])
    steady = read_form(make_rides(260, drift=0.0)[0])
    assert "Hausse etablie" in form_trend(rise)
    assert "sans alerte" in form_trend(fall)
    assert "trop peu pour conclure" in form_trend(steady)
