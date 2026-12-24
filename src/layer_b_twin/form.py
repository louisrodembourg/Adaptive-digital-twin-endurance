"""
La forme lue a chaque sortie, et non aux seuls efforts maximaux.

La cible historique du depot est un maximum glissant : elle ne bouge que si
l'athlete force, et rouler plus souvent suffit a la relever. Ici, chaque sortie
compte. La question est celle d'un entraineur : « a cette frequence cardiaque
et pour cette duree, quelle puissance attendre de lui aujourd'hui ? »

    100 ln(NP) = niveau(t) + b1 * FC + b2 * ln(duree) + bruit
    niveau(t + 1 jour) = niveau(t) + derive

Un filtre de Kalman suit le niveau. En 100 * ln, une erreur de 1 se lit comme
environ 1 % de puissance.

Ce que ce module ne dit pas : la FC de la sortie est CONNUE au moment de la
juger. C'est un jugement, pas une prevision de performance. Et la chaleur, la
derive cardiaque ou un capteur peuvent passer pour de la forme. Protocole :
`docs/form_protocol.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

from ..config import load_params

BIKE_SPORTS = ("bike", "virtualride")
HR_CENTRE = 140.0               # simple origine de l'axe, sans effet sur les predictions
BURN = 10                       # sorties hors vraisemblance : l'etat initial est diffus
START = np.log([50.0, 0.1])     # point de depart de l'optimiseur : ln(bruit), ln(derive)


@njit(cache=True)
def kalman(y, X, day, q, r, start_state, start_cov, start_day):
    """Une passe : prediction AVANT chaque sortie, puis mise a jour. Etat 0 = niveau."""
    n, k = X.shape
    m, P = start_state.copy(), start_cov.copy()
    pred, var = np.empty(n), np.empty(n)
    states, covs = np.empty((n, k)), np.empty((n, k, k))
    previous = start_day
    for i in range(n):
        P[0, 0] += q * (day[i] - previous)
        previous = day[i]
        x = X[i]
        Px = P @ x
        s = x @ Px + r
        pred[i], var[i] = x @ m, s
        gain = Px / s
        m = m + gain * (y[i] - pred[i])
        P = P - np.outer(gain, Px)
        states[i], covs[i] = m, P
    return pred, var, states, covs


def diffuse(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Un etat initial qui ne sait rien : le niveau vient des donnees."""
    cov = np.diag(np.full(k, 20.0**2))
    cov[0, 0] = 1000.0**2
    return np.zeros(k), cov


def fit(y, X, day, moving: bool = True, start: np.ndarray = START) -> np.ndarray:
    """Maximum de vraisemblance sur des sorties PASSEES. Rend ln(bruit), ln(derive)."""
    m0, P0 = diffuse(X.shape[1])

    def nll(theta):
        q = np.exp(theta[1]) if moving else 0.0
        pred, var, _, _ = kalman(y, X, day, q, np.exp(theta[0]), m0, P0, day[0])
        e, v = (y - pred)[BURN:], var[BURN:]
        return 0.5 * float(np.sum(np.log(v) + e * e / v)) + 1e-3 * float(np.sum(theta**2))

    best = minimize(nll, start if moving else start[:1], method="Nelder-Mead",
                    options={"xatol": 1e-2, "fatol": 1e-3, "maxiter": 300}).x
    return best if moving else np.array([best[0], start[1]])


def level_change(y, X, day, q: float, r: float, lookback_days: float,
                 now: float) -> tuple[float, float, np.ndarray] | None:
    """
    Niveau a `now` moins niveau `lookback_days` plus tot : (ecart, variance, etat).

    Le niveau passe est recopie dans l'etat et mis a jour avec le reste.
    Soustraire deux niveaux filtres separement compterait deux fois leur erreur
    commune — celle des pentes b1 et b2 — et rendrait l'alerte trop timide.
    L'etat rendu est [niveau actuel, b1, b2, ..., niveau passe].
    """
    then = now - lookback_days
    past = day <= then
    if past.sum() < BURN or (~past).sum() == 0:
        return None
    k = X.shape[1]
    _, _, states, covs = kalman(y[past], X[past], day[past], q, r, *diffuse(k), day[0])
    m, P = states[-1], covs[-1].copy()
    P[0, 0] += q * (then - day[past][-1])
    copy = np.vstack([np.eye(k), np.eye(k)[0]])
    wide = np.column_stack([X[~past], np.zeros((~past).sum())])
    _, _, states, covs = kalman(y[~past], wide, day[~past], q, r, copy @ m,
                                copy @ P @ copy.T, then)
    m, P = states[-1], covs[-1]
    drift = q * (now - day[-1])
    return float(m[0] - m[k]), float(P[0, 0] + P[k, k] - 2 * P[0, k] + drift), m


def probability_of_drop(change: float, variance: float) -> float:
    """Probabilite que le niveau ait baisse, selon le modele."""
    return 0.5 * (1.0 - erf(change / sqrt(2.0 * variance)))


# ── donnees ───────────────────────────────────────────────────────────────


def keep_rides(rides: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Les filtres du protocole, et rien d'autre. Colonnes : time, hr, seconds, np_w."""
    p = params or load_params()["form"]
    ok = (rides["seconds"].ge(p["min_duration_s"])
          & rides["hr"].between(*p["hr_bpm"]) & rides["np_w"].between(*p["power_w"]))
    return rides[ok].sort_values("time").reset_index(drop=True)


def rides_from_sessions(sessions: pd.DataFrame) -> pd.DataFrame:
    """Les sorties velo exploitables du depot, au format de ce module."""
    needed = {"sport", "start_time", "hr_mean", "duration_total_s", "normalized_power"}
    if sessions.empty or not needed <= set(sessions.columns):
        return pd.DataFrame(columns=["time", "hr", "seconds", "np_w"])
    s = sessions[sessions["sport"].astype(str).str.lower().str.startswith(BIKE_SPORTS)]
    return keep_rides(pd.DataFrame({"time": s["start_time"], "hr": s["hr_mean"],
                                    "seconds": s["duration_total_s"],
                                    "np_w": s["normalized_power"]}))


def design(rides: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cible, regresseurs, jour) d'une table de sorties triee."""
    date = pd.to_datetime(rides["time"]).dt.normalize()
    y = 100.0 * np.log(rides["np_w"].to_numpy(float))
    X = np.column_stack([np.ones(len(y)), (rides["hr"].to_numpy(float) - HR_CENTRE) / 10.0,
                         np.log(rides["seconds"].to_numpy(float) / 3600.0)])
    return y, X, (date - date.iloc[0]).dt.days.to_numpy(float)


# ── lecture pour l'athlete ────────────────────────────────────────────────


@dataclass(frozen=True)
class FormReading:
    """Ce que le jumeau dit d'un athlete aujourd'hui."""

    rides: pd.DataFrame          # une ligne par sortie : attendu, bornes, ecart, forme
    hr_ref: float                # FC a laquelle la forme est exprimee
    noise_pct: float             # dispersion d'une sortie autour de l'attendu
    change_pct: float | None     # variation du niveau depuis `lookback_days`
    p_drop: float | None
    lookback_days: int

    @property
    def watts(self) -> float:
        return float(self.rides["form_w"].iloc[-1])


def read_form(rides: pd.DataFrame, params: dict | None = None) -> FormReading | None:
    """
    Suit la forme sur tout l'historique. `None` si l'historique est trop court.

    La forme s'exprime en watts attendus pour une heure a la FC mediane de
    l'athlete : un niveau en logarithme ne parle a personne.
    """
    p = params or load_params()["form"]
    rides = keep_rides(rides, p)
    if len(rides) < p["min_rides"]:
        return None
    y, X, day = design(rides)
    theta = fit(y, X, day)
    r, q = float(np.exp(theta[0])), float(np.exp(theta[1]))
    pred, var, states, covs = kalman(y, X, day, q, r, *diffuse(X.shape[1]), day[0])

    hr_ref = float(rides["hr"].median())
    x_ref = np.array([1.0, (hr_ref - HR_CENTRE) / 10.0, 0.0])
    level = states @ x_ref
    sd = np.sqrt(np.einsum("i,nij,j->n", x_ref, covs, x_ref))
    half = p["interval_z"] * np.sqrt(var)
    table = rides.assign(
        expected_w=np.exp(pred / 100), low_w=np.exp((pred - half) / 100),
        high_w=np.exp((pred + half) / 100), gap_pct=y - pred,
        form_w=np.exp(level / 100), form_low_w=np.exp((level - p["interval_z"] * sd) / 100),
        form_high_w=np.exp((level + p["interval_z"] * sd) / 100))
    # Tant que l'etat initial diffus domine, « attendu » ne veut rien dire.
    table = table.iloc[BURN:].reset_index(drop=True)

    lookback = int(p["lookback_days"])
    found = level_change(y, X, day, q, r, lookback, day[-1])
    change, p_drop = (None, None)
    if found is not None and (day > day[-1] - lookback).sum() >= p["min_rides_per_window"]:
        change, p_drop = found[0], probability_of_drop(found[0], found[1])
    return FormReading(table, hr_ref, float(np.sqrt(r)), change, p_drop, lookback)
