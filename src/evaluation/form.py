"""
Ce que vaut la forme lue a chaque sortie, mesure hors echantillon.

Trois questions, dans l'ordre du protocole (`docs/form_protocol.md`) :

1. suivre un niveau qui bouge predit-il mieux qu'un niveau fixe ?
2. ce gain survit-il quand on melange l'ordre des sorties (placebo) ?
3. quand le jumeau annonce une baisse, les sorties suivantes la confirment-elles ?

Le placebo tranche un piege precis. « Bat la derniere valeur chez 61 athletes
sur 61 » a l'air ecrasant, mais recopier une sortie, c'est recopier son bruit :
on perd contre un niveau moyen meme si la forme n'a jamais bouge.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ..config import load_params
from ..layer_b_twin.form import (
    BIKE_SPORTS,
    BURN,
    START,
    design,
    diffuse,
    fit,
    kalman,
    keep_rides,
    level_change,
    probability_of_drop,
)
from ..layer_b_twin.load_model import compute_load_curves
from .baselines import EwmaBaseline, LastValueBaseline, MeanBaseline
from .metrics import interval_coverage, paired_block_bootstrap
from .validation import horizon_splits

HORIZON, MIN_TRAIN = 28, 180
PAIRS = [("twin", "static"), ("twin", "static+last"), ("twin", "static+ewma"),
         ("twin+load", "twin"), ("static+load", "static"),
         ("twin", "last"), ("twin", "ewma"), ("twin", "mean")]
MODELS = ["twin", "static", "twin+load", "static+load", "static+last", "static+ewma",
          "last", "ewma", "mean"]


def _folds(day: np.ndarray, min_train_rides: int) -> list[tuple[slice, slice]]:
    dates = pd.Series(pd.Timestamp("2000-01-01") + pd.to_timedelta(day, unit="D"))
    return [f for f in horizon_splits(dates, HORIZON, MIN_TRAIN, HORIZON)
            if f[0].stop >= min_train_rides]


def _load_design(rides: pd.DataFrame, daily: pd.DataFrame) -> np.ndarray:
    """Charge lue la VEILLE : une sortie ne doit pas aider a se predire elle-meme."""
    p = load_params()["twin"]
    curves = compute_load_curves(daily, float(p["tau1_prior_days"]), float(p["tau2_prior_days"]),
                                 trimp_column="trimp_bike").to_frame()
    curves = curves.set_index("date")[["fitness", "fatigue"]] / 100.0
    date = pd.to_datetime(rides["time"]).dt.normalize()
    return curves.reindex(date - pd.Timedelta(days=1)).fillna(0.0).to_numpy()


def predict_rides(y, X, day, load: np.ndarray | None = None,
                  modes: tuple[str, ...] = ("online", "28-day"),
                  min_folds: int = 8) -> pd.DataFrame | None:
    """
    Chaque variante sur les memes sorties. `None` si l'historique est trop court.

    `online` : le filtre se met a jour apres chaque sortie et juge la suivante.
    `28-day` : rien n'est mis a jour apres l'origine du pli.
    Bruit et derive ne sont estimes que sur les sorties d'avant l'origine.
    """
    folds = _folds(day, load_params()["form"]["min_rides"])
    if len(folds) < min_folds:
        return None
    designs = {"twin": X, "static": X}
    if load is not None:
        designs |= {"twin+load": np.column_stack([X, load]),
                    "static+load": np.column_stack([X, load])}
    halflife = EwmaBaseline().halflife
    theta = dict.fromkeys(designs, START)
    out = []
    for f, (tr, te) in enumerate(folds):
        n = tr.stop
        for name, D in designs.items():
            theta[name] = fit(y[tr], D[tr], day[tr], name.startswith("twin"), theta[name])
        for mode in modes:
            rows = pd.DataFrame({"mode": mode, "fold": f, "i": np.arange(te.start, te.stop),
                                 "y": y[te]})
            for name, D in designs.items():
                r = float(np.exp(theta[name][0]))
                q = float(np.exp(theta[name][1])) if name.startswith("twin") else 0.0
                pred, var, states, covs = kalman(y[: te.stop], D[: te.stop], day[: te.stop],
                                                 q, r, *diffuse(D.shape[1]), day[0])
                if mode == "28-day":
                    cov = np.broadcast_to(covs[n - 1], (te.stop - te.start, *covs[0].shape)).copy()
                    cov[:, 0, 0] += q * (day[te] - day[n - 1])
                    pred = np.concatenate([pred[:n], D[te] @ states[n - 1]])
                    var = np.concatenate([var[:n], np.einsum("ij,ijk,ik->i", D[te], cov, D[te]) + r])
                z = np.abs(y[tr] - pred[:n])[BURN:] / np.sqrt(var[BURN:n])
                rows[name] = pred[te]
                rows[f"{name}:sd"] = np.sqrt(var[te])
                rows[f"{name}:k"] = np.quantile(z, 0.9)
                if name == "static":
                    last, ewma = [], []
                    for i in range(te.start, te.stop):
                        seen = i if mode == "online" else n
                        res = y[:seen] - D[:seen] @ states[seen - 1]
                        weights = 0.5 ** (np.arange(seen)[::-1] / halflife)
                        last.append(res[-1])
                        ewma.append(float(weights @ res / weights.sum()))
                    rows["static+last"] = pred[te] + last
                    rows["static+ewma"] = pred[te] + ewma
            if load is not None:
                for name, cls in (("last", LastValueBaseline), ("ewma", EwmaBaseline),
                                  ("mean", MeanBaseline)):
                    rows[name] = [cls().fit(None, y[: i if mode == "online" else n]).predict([0])[0]
                                  for i in range(te.start, te.stop)]
            out.append(rows)
    return pd.concat(out, ignore_index=True)


def score(table: pd.DataFrame, n_boot: int = 10000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(erreur et couverture par variante, gains apparies avec intervalle)."""
    z90 = load_params()["form"]["interval_z"]
    scores, pairs = [], []
    for mode, g in table.groupby("mode", sort=False):
        for name in (m for m in MODELS if m in g):
            row = {"mode": mode, "model": name,
                   "rmse": float(np.sqrt(np.mean((g["y"] - g[name]) ** 2)))}
            if f"{name}:sd" in g:
                for label, k in (("cover_gauss", z90), ("cover_scaled", g[f"{name}:k"])):
                    half = k * g[f"{name}:sd"]
                    row[label] = interval_coverage(g["y"], g[name] - half, g[name] + half)
                    row[label.replace("cover", "half")] = float(np.median(half))
            scores.append(row)
        for a, b in (p for p in PAIRS if p[0] in g and p[1] in g):
            pairs.append({"mode": mode, "a": a, "b": b,
                          **paired_block_bootstrap(g["y"], g[a], g[b], g["fold"], n_boot=n_boot)})
    return pd.DataFrame(scores), pd.DataFrame(pairs)


def alerts(y, X, day) -> pd.DataFrame:
    """
    Une decision par pli, jugee sur les seules sorties des 28 jours suivants.

    `below` : l'athlete a-t-il roule sous son niveau d'il y a 28 jours, a FC et
    duree egales ? C'est le meme evenement qu'il y ait alerte ou non, sans quoi
    le taux de base ne se comparerait pas.
    """
    p = load_params()["form"]
    rows, theta = [], START
    for tr, te in _folds(day, p["min_rides"]):
        n = tr.stop
        now = MIN_TRAIN + HORIZON * ((day[te.start] - MIN_TRAIN - 1) // HORIZON)
        theta = fit(y[tr], X[tr], day[tr], True, theta)
        recent = int((day[tr] > now - p["lookback_days"]).sum())
        if min(recent, te.stop - te.start) < p["min_rides_per_window"]:
            continue
        found = level_change(y[tr], X[tr], day[tr], float(np.exp(theta[1])),
                             float(np.exp(theta[0])), p["lookback_days"], now)
        if found is None:
            continue
        change, variance, m = found
        old = np.concatenate([[m[-1]], m[1:-1]])       # niveau d'il y a 28 jours, pentes actuelles
        drop = probability_of_drop(change, variance)
        rows.append({"origin": now, "n_train": n, "change": change, "p_drop": drop,
                     "alert": "baisse" if drop >= p["alert_probability"]
                     else "hausse" if 1 - drop >= p["alert_probability"] else "",
                     "next_gap": float(np.mean(y[te] - X[te] @ old))})
    out = pd.DataFrame(rows)
    return out.assign(below=out["next_gap"] < 0) if len(out) else out


# ── cohorte ───────────────────────────────────────────────────────────────


def cohort_rides(cache: Path) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Les athletes de `cli cohort`, par la meme regle, avec FC, duree et puissance."""
    from ..ingestion.opendata import read_summary
    from ..pipeline.orchestrator import build_daily_load
    from .cohort import CohortCriteria, screen_cache

    for frames in screen_cache(cache, CohortCriteria()):
        path = next(iter(sorted(Path(cache).glob(f"*{frames.uuid}*.zip"))))
        rows = [{"time": pd.Timestamp(r.date), "hr": r.metric("average_hr"),
                 "seconds": r.metric("workout_time"), "np_w": r.metric("coggan_np")}
                for r in read_summary(path).rides
                if r.date is not None and str(r.sport or "").lower().startswith(BIKE_SPORTS)]
        rides = pd.DataFrame(rows).astype({"hr": float, "seconds": float, "np_w": float})
        yield frames.uuid, keep_rides(rides), build_daily_load(frames.sessions)


def _athlete(job) -> dict | None:
    """Mesure, puis placebos, d'un athlete. Fonction de module : elle part en processus."""
    uuid, rides, daily, n_placebos, seed, full = job
    if len(rides) < 60:
        return None
    y, X, day = design(rides)
    table = predict_rides(y, X, day, _load_design(rides, daily) if full else None,
                          ("online", "28-day") if full else ("online",))
    if table is None:
        return None
    scores, pairs = score(table)
    out = {"scores": [scores.assign(uuid=uuid)], "pairs": [pairs.assign(uuid=uuid, draw=-1)],
           "alerts": [alerts(y, X, day).assign(uuid=uuid, draw=-1)]}
    for k in range(n_placebos):
        order = np.random.default_rng([seed, k, len(y)]).permutation(len(y))
        fake = predict_rides(y[order], X[order], day, None, ("online",))
        out["pairs"].append(score(fake, n_boot=1000)[1].assign(uuid=uuid, draw=k))
        out["alerts"].append(alerts(y[order], X[order], day).assign(uuid=uuid, draw=k))
    return out


def run(athletes, n_placebos: int = 0, seed: int = 0, full: bool = True,
        workers: int = 1) -> dict[str, pd.DataFrame]:
    """`draw` vaut -1 pour la mesure, sinon le numero du placebo."""
    jobs = [(u, r, d, n_placebos, seed, full) for u, r, d in athletes]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = [x for x in pool.map(_athlete, jobs) if x is not None]
    else:
        done = [x for x in map(_athlete, jobs) if x is not None]
    if not done:
        return {}
    return {key: pd.concat([t for x in done for t in x[key]], ignore_index=True)
            for key in ("scores", "pairs", "alerts")}


def summarise_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """La distribution sur les athletes, mesure seulement."""
    rows = []
    for (mode, a, b), g in pairs[pairs["draw"] < 0].groupby(["mode", "a", "b"], sort=False):
        won = int((g["skill"] > 0).sum())
        rows.append({"mode": mode, "a": a, "b": b, "athletes": len(g),
                     "mediane": g["skill"].median(), "gain>0": won,
                     "IC>0": int((g["ci_low"] > 0).sum()), "IC<0": int((g["ci_high"] < 0).sum()),
                     "p_signe": binomtest(won, len(g)).pvalue})
    return pd.DataFrame(rows)


def summarise_placebos(pairs: pd.DataFrame) -> pd.DataFrame:
    """Mesure contre placebos, un comptage par cohorte tiree."""
    rows = []
    for (a, b), g in pairs[pairs["mode"] == "online"].groupby(["a", "b"], sort=False):
        if (g["draw"] >= 0).sum() == 0:
            continue
        by = g.groupby("draw").agg(mediane=("skill", "median"),
                                   gain=("skill", lambda s: int((s > 0).sum())),
                                   ic=("ci_low", lambda s: int((s > 0).sum())))
        real, fake = by.loc[-1], by.drop(-1)
        rows.append({"a": a, "b": b, "mediane": real["mediane"],
                     "placebo_mediane": fake["mediane"].median(),
                     "gain>0": int(real["gain"]), "placebo_gain_max": int(fake["gain"].max()),
                     "IC>0": int(real["ic"]), "placebo_IC_median": fake["ic"].median(),
                     "placebo_IC_max": int(fake["ic"].max())})
    return pd.DataFrame(rows)


def summarise_alerts(table: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Taux de confirmation par sens, intervalle par reechantillonnage des ATHLETES."""
    rows = []
    for source, g in (("mesure", table[table["draw"] < 0]), ("placebo", table[table["draw"] >= 0])):
        for kind in ("baisse", "hausse"):
            if g.empty:
                continue
            hit = g["below"] if kind == "baisse" else ~g["below"]
            a = g["alert"] == kind
            per = pd.DataFrame({"uuid": g["uuid"], "n": a, "ok": a & hit}).groupby("uuid").sum()
            n, ok = per["n"].to_numpy(), per["ok"].to_numpy()
            low = high = float("nan")
            if n.sum():
                pick = np.random.default_rng(seed).integers(0, len(per), (n_boot, len(per)))
                total = n[pick].sum(1)
                low, high = np.quantile((ok[pick].sum(1) / np.maximum(total, 1))[total > 0],
                                        [0.025, 0.975])
            rows.append({"source": source, "alerte": kind, "decisions": len(g),
                         "alertes": int(n.sum()), "athletes": int((n > 0).sum()),
                         "confirmees": ok.sum() / n.sum() if n.sum() else float("nan"),
                         "ic_bas": low, "ic_haut": high, "taux_base": float(hit.mean())})
    return pd.DataFrame(rows)
