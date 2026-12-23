"""
Controles negatifs : la charge « predit-elle » encore quand elle ne peut pas ?

Le resultat principal du depot oppose la charge velo a une enveloppe de
puissance, soit un MAXIMUM glissant sur 42 jours. Un maximum pris sur plus de
tirages est plus grand : une periode ou l'athlete roule beaucoup a donc une
enveloppe plus haute par simple arithmetique, meme si sa forme n'a pas bouge.
Or c'est aussi une periode de charge elevee. `plan_rules.py` avait rencontre ce
piege sur les bornes du planificateur ; le resultat principal, lui, n'avait
jamais ete confronte au meme controle.

Deux placebos, qui detruisent le lien physiologique et gardent l'arithmetique :

- ``permutation`` : les puissances mesurees sont redistribuees au hasard entre
  les sorties. Dates, nombre de sorties et charge sont intacts. Ce qui reste
  « predictible » ne vient que du nombre de tirages dans la fenetre.
- ``decalage`` : la suite des puissances est decalee circulairement d'un nombre
  aleatoire de sorties. Elle garde sa propre inertie — ses periodes hautes et
  basses — mais n'est plus alignee sur la charge.

Le second ne se deduit pas du premier : la permutation rend la cible
stationnaire, ce qui rend la moyenne plus difficile a battre.

La part des placebos « detectes » est le VRAI taux de faux positifs du verdict,
a comparer aux 2,5 % que promet un intervalle bilateral a 95 %. Et la part des
placebos au gain positif est la vraie base du test de signe de la cohorte, qui
suppose une chance sur deux.

Un troisieme controle, ``charge gelee``, porte sur l'usage et non sur la
causalite : les variantes de charge lisent l'entrainement REALISE pendant les 28
jours a predire. C'est voulu — la question est « la charge porte-t-elle une
information ? » — mais personne ne connait cette charge le jour ou il prevoit.
Le controle la remplace par la moyenne des 28 jours precedant l'origine.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .baselines import MeanBaseline
from .cohort import AthleteFrames
from .foundation import build_forecast_context
from .metrics import paired_block_bootstrap
from .report import banister_predictor
from .validation import Predictor, cross_validate, horizon_splits

log = logging.getLogger(__name__)

PLACEBOS: tuple[str, ...] = ("permutation", "decalage")


@dataclass(frozen=True)
class Protocol:
    """Les reglages du protocole publie, repris sans en changer un seul."""

    tau1: float = 42.0
    tau2: float = 12.0
    horizon_days: int = 28
    min_train_days: int = 180
    window_days: int = 42
    min_periods: int = 3


def make_placebo(values: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Rend les memes valeurs, privees de leur alignement avec la charge."""
    values = np.asarray(values, dtype=float)
    if kind == "permutation":
        return rng.permutation(values)
    if kind == "decalage":
        # Un decalage trop court laisserait l'alignement presque intact, et le
        # placebo n'en serait pas un : au moins un dixieme de l'historique, de
        # chaque cote puisque le decalage est circulaire.
        margin = max(1, values.size // 10)
        return np.roll(values, int(rng.integers(margin, values.size - margin)))
    raise ValueError(f"Placebo inconnu : {kind!r}. Connus : {', '.join(PLACEBOS)}.")


def frozen_load_predictor(daily_load: pd.DataFrame, load_column: str,
                          tau1: float = 42.0, tau2: float = 12.0,
                          lookback_days: int = 28) -> Predictor:
    """
    Le meme modele de charge, prive de la charge a venir.

    Apres le dernier jour d'entrainement connu, la charge vaut la moyenne des
    `lookback_days` jours precedents : l'hypothese « il continue comme
    maintenant », la seule disponible sans plan declare.
    """
    dates = pd.to_datetime(daily_load["date"])

    def predict(dates_tr, y_tr, dates_te):
        origin = pd.Timestamp(pd.to_datetime(pd.Series(dates_tr)).max())
        known = dates <= origin
        recent = known & (dates > origin - pd.Timedelta(days=lookback_days))
        frozen = daily_load.copy()
        frozen[load_column] = frozen[load_column].astype(float)
        frozen.loc[~known, load_column] = float(frozen.loc[recent, load_column].mean())
        model = banister_predictor(frozen, tau1, tau2, load_columns=(load_column,))
        return model(dates_tr, y_tr, dates_te)

    return predict


def _dense(observations: pd.DataFrame, daily_load: pd.DataFrame, column: str,
           protocol: Protocol) -> pd.DataFrame:
    context = build_forecast_context(
        observations.rename(columns={column: "pi"})[["date", "pi"]], daily_load, "pi",
        window_days=protocol.window_days, min_periods=protocol.min_periods)
    return (context.frame[[context.target_column]].dropna()
            .rename(columns={context.target_column: "perf"}).reset_index())


def _score(dense: pd.DataFrame, splits: list, model: Predictor,
           n_boot: int, seed: int = 0) -> dict:
    """Le gain contre « predire la moyenne », avec l'intervalle du depot."""
    y = dense["perf"].to_numpy()
    a = cross_validate("charge", model, dense["date"], y, splits=splits)
    b = cross_validate("moyenne", MeanBaseline().fit_predict, dense["date"], y, splits=splits)
    if a.y_true.size == 0 or a.y_true.shape != b.y_true.shape:
        return {"skill": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "p_a_better": float("nan"), "n_blocks": 0}
    return paired_block_bootstrap(a.y_true, a.y_pred, b.y_pred, a.blocks,
                                  n_boot=n_boot, seed=seed)


def run_controls(observations: pd.DataFrame, daily_load: pd.DataFrame,
                 value_column: str = "pi", load_column: str = "trimp_bike",
                 n_placebos: int = 200, n_boot_placebo: int = 1000,
                 protocol: Protocol | None = None, seed: int = 0) -> pd.DataFrame:
    """
    Rejoue le resultat principal, puis ses controles negatifs.

    Une ligne par tirage. La ligne ``mesure`` est le resultat publie ; elle
    passe par les memes fonctions que `cli evaluate` et doit en redonner le
    chiffre exact.
    """
    protocol = protocol or Protocol()
    source = observations[["date", value_column]].dropna().sort_values("date")
    dense = _dense(source, daily_load, value_column, protocol)
    # Un placebo garde les dates : l'enveloppe est definie les memes jours et
    # les plis sont donc les memes, a l'identique.
    splits = list(horizon_splits(dense["date"], horizon_days=protocol.horizon_days,
                                 min_train_days=protocol.min_train_days,
                                 step_days=protocol.horizon_days))
    if not splits:
        return pd.DataFrame()
    model = banister_predictor(daily_load, protocol.tau1, protocol.tau2,
                               load_columns=(load_column,))
    frozen = frozen_load_predictor(daily_load, load_column, protocol.tau1, protocol.tau2)
    rows = [
        {"controle": "mesure", "tirage": 0, **_score(dense, splits, model, 10000)},
        {"controle": "charge gelee", "tirage": 0, **_score(dense, splits, frozen, 10000)},
    ]
    rng = np.random.default_rng(seed)
    values = source[value_column].to_numpy()
    for kind in PLACEBOS:
        for i in range(n_placebos):
            shuffled = source.assign(**{value_column: make_placebo(values, kind, rng)})
            placebo = _dense(shuffled, daily_load, value_column, protocol)
            rows.append({"controle": kind, "tirage": i,
                         **_score(placebo, splits, model, n_boot_placebo)})
    return pd.DataFrame(rows)


def summarise_controls(table: pd.DataFrame) -> pd.DataFrame:
    """
    Resume chaque placebo face au gain mesure.

    `p_placebo` compte la mesure parmi les tirages, (1 + depassements) /
    (1 + tirages) : une p-value de permutation ne peut pas valoir zero.
    """
    if table.empty:
        return pd.DataFrame()
    observed = float(table.loc[table["controle"] == "mesure", "skill"].iloc[0])
    rows = []
    for kind in PLACEBOS:
        g = table[(table["controle"] == kind) & table["skill"].notna()]
        if g.empty:
            continue
        rows.append({
            "placebo": kind,
            "tirages": len(g),
            "gain_median": float(g["skill"].median()),
            "gain_q95": float(g["skill"].quantile(0.95)),
            "part_gain_positif": float((g["skill"] > 0).mean()),
            "part_detectes": float((g["ci_low"] > 0).mean()),
            "gain_mesure": observed,
            "p_placebo": float((1 + (g["skill"] >= observed).sum()) / (1 + len(g))),
        })
    return pd.DataFrame(rows)


def format_controls(table: pd.DataFrame, summary: pd.DataFrame) -> str:
    """Rend les controles lisibles en terminal."""
    if table.empty:
        return "Historique trop court : aucun pli, donc aucun controle."
    lines = []
    for label in ("mesure", "charge gelee"):
        r = table[table["controle"] == label].iloc[0]
        lines.append(f"{label:14s} gain {r['skill']:+.3f}  "
                     f"IC 95 % [{r['ci_low']:+.3f} · {r['ci_high']:+.3f}]")
    lines += ["", f"{'placebo':14s} {'tirages':>8s} {'gain med.':>10s} {'q95':>8s} "
              f"{'gain > 0':>9s} {'detectes':>9s} {'p':>8s}", "-" * 72]
    for _, r in summary.iterrows():
        lines.append(f"{r['placebo']:14s} {int(r['tirages']):8d} {r['gain_median']:+10.3f} "
                     f"{r['gain_q95']:+8.3f} {r['part_gain_positif']:9.1%} "
                     f"{r['part_detectes']:9.1%} {r['p_placebo']:8.4f}")
    lines += ["", "  « detectes » devrait valoir 2,5 % si l'intervalle etait juste ;",
              "  « gain > 0 » devrait valoir 50 % si le test de signe l'etait."]
    return "\n".join(lines)


# ── a l'echelle de la cohorte ─────────────────────────────────────────────

def run_cohort_controls(athletes: list[AthleteFrames], n_placebos: int = 40,
                        n_boot_placebo: int = 400, protocol: Protocol | None = None,
                        seed: int = 0) -> pd.DataFrame:
    """
    Les memes controles chez chaque athlete de la cohorte.

    C'est la seule facon de savoir combien des athletes « detectes » le
    seraient sans aucun lien entre charge et puissance : le taux mesure chez
    l'athlete de reference ne se transporte pas a des calendriers differents.
    """
    from ..pipeline.orchestrator import build_daily_load

    tables = []
    for k, frames in enumerate(athletes):
        try:
            table = run_controls(frames.power, build_daily_load(frames.sessions),
                                 n_placebos=n_placebos, n_boot_placebo=n_boot_placebo,
                                 protocol=protocol, seed=seed + k)
        except Exception as exc:        # meme regle que `run_cohort`
            log.warning("%s : %s", frames.uuid[:8], exc)
            continue
        if not table.empty:
            tables.append(table.assign(uuid=frames.uuid))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def summarise_cohort_controls(table: pd.DataFrame) -> pd.DataFrame:
    """
    Combien d'athletes sortiraient « detectes » par pure arithmetique ?

    Le tirage `i` de tous les athletes forme UNE cohorte placebo. Compter
    dessus, comme sur la vraie, donne la distribution nulle du nombre de
    detectes, du nombre d'intervalles entierement negatifs et du nombre de
    gains positifs — sans supposer 2,5 % ni 50 %.
    """
    if table.empty:
        return pd.DataFrame()
    counts = (table.assign(positif=table["skill"] > 0, detecte=table["ci_low"] > 0,
                           contre=table["ci_high"] < 0)
              .groupby(["controle", "tirage"])[["positif", "detecte", "contre"]].sum())
    real = counts.loc[("mesure", 0)]
    rows = []
    for kind in PLACEBOS:
        null = counts.loc[kind]
        for column in ("detecte", "contre", "positif"):
            rows.append({
                "placebo": kind,
                "compte": column,
                "athletes": int(table["uuid"].nunique()),
                "mesure": int(real[column]),
                "placebo_median": float(null[column].median()),
                "placebo_q95": float(null[column].quantile(0.95)),
                "p_placebo": float((1 + (null[column] >= real[column]).sum())
                                   / (1 + len(null))),
            })
    return pd.DataFrame(rows)
