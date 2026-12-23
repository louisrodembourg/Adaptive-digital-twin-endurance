"""
Prototype of `proposal/PROTOCOL.md`: latent form, read from every ride.

    python proposal/latent_form.py                      # reference athlete (demo/processed)
    python proposal/latent_form.py --cohort CACHE_DIR   # the `cli cohort` athletes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.baselines import (  # noqa: E402
    EwmaBaseline,
    LastValueBaseline,
    MeanBaseline,
)
from src.evaluation.metrics import interval_coverage, paired_block_bootstrap  # noqa: E402
from src.evaluation.report import BIKE_SPORTS  # noqa: E402
from src.evaluation.validation import horizon_splits  # noqa: E402
from src.layer_b_twin.load_model import compute_load_curves  # noqa: E402

HALFLIFE = EwmaBaseline().halflife
Z90 = 1.6448536269514722
BURN = 10                       # rides left out of the likelihood (diffuse start)
MIN_TRAIN_RIDES = 30            # amendment, see PROTOCOL.md
PAIRS = [("twin", "static"), ("twin", "static+last"), ("twin", "static+ewma"),
         ("twin+load", "twin"), ("static+load", "static"),
         ("twin", "last"), ("twin", "ewma"), ("twin", "mean")]
MODELS = ["twin", "static", "twin+load", "static+load", "static+last", "static+ewma",
          "last", "ewma", "mean"]


@njit(cache=True)
def kalman(y, X, day, q, r, start_state, start_cov, start_day):
    """One pass: prediction BEFORE each ride, then update. State 0 is the level."""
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
    cov = np.diag(np.full(k, 20.0**2))
    cov[0, 0] = 1000.0**2
    return np.zeros(k), cov


def fit(y, X, day, moving: bool, start: np.ndarray) -> np.ndarray:
    """Maximum likelihood on past rides. Returns log-variances (r, q)."""
    m0, P0 = diffuse(X.shape[1])

    def nll(theta):
        q = np.exp(theta[1]) if moving else 0.0
        pred, var, _, _ = kalman(y, X, day, q, np.exp(theta[0]), m0, P0, day[0])
        e, v = (y - pred)[BURN:], var[BURN:]
        return 0.5 * float(np.sum(np.log(v) + e * e / v)) + 1e-3 * float(np.sum(theta**2))

    x0 = start if moving else start[:1]
    best = minimize(nll, x0, method="Nelder-Mead",
                    options={"xatol": 1e-2, "fatol": 1e-3, "maxiter": 300}).x
    return best if moving else np.array([best[0], start[1]])


def evaluate(rides: pd.DataFrame, daily: pd.DataFrame, min_folds: int = 8) -> dict | None:
    """Every variant on the same rides, both horizons. `None` if history is too short."""
    rides = rides.sort_values("time").reset_index(drop=True)
    date = pd.to_datetime(rides["time"]).dt.normalize()
    folds = list(horizon_splits(date, horizon_days=28, min_train_days=180, step_days=28))
    folds = [f for f in folds if f[0].stop >= MIN_TRAIN_RIDES]
    if len(folds) < min_folds:
        return None
    y = 100.0 * np.log(rides["np_w"].to_numpy(float))
    day = (date - date.iloc[0]).dt.days.to_numpy(float)
    base = np.column_stack([np.ones(len(y)), (rides["hr"].to_numpy(float) - 140.0) / 10.0,
                            np.log(rides["seconds"].to_numpy(float) / 3600.0)])
    # Load read the day before: a ride must not help predict itself.
    curves = compute_load_curves(daily, 42.0, 12.0, trimp_column="trimp_bike").to_frame()
    curves = curves.set_index("date")[["fitness", "fatigue"]] / 100.0
    before = curves.reindex(date - pd.Timedelta(days=1)).fillna(0.0).to_numpy()
    designs = {"twin": base, "static": base,
               "twin+load": np.column_stack([base, before]),
               "static+load": np.column_stack([base, before])}
    theta = {name: np.log([50.0, 0.1]) for name in designs}

    out = []
    for f, (tr, te) in enumerate(folds):
        n = tr.stop
        for mode in ("online", "28-day"):
            rows = pd.DataFrame({"mode": mode, "fold": f, "i": np.arange(te.start, te.stop),
                                 "y": y[te]})
            for name, X in designs.items():
                moving = name.startswith("twin")
                if mode == "online":
                    theta[name] = fit(y[tr], X[tr], day[tr], moving, theta[name])
                r = float(np.exp(theta[name][0]))
                q = float(np.exp(theta[name][1])) if moving else 0.0
                pred, var, states, covs = kalman(y[: te.stop], X[: te.stop], day[: te.stop],
                                                 q, r, *diffuse(X.shape[1]), day[0])
                if mode == "28-day":
                    cov = np.broadcast_to(covs[n - 1], (te.stop - te.start, *covs[0].shape)).copy()
                    cov[:, 0, 0] += q * (day[te] - day[n - 1])
                    pred = np.concatenate([pred[:n], X[te] @ states[n - 1]])
                    var = np.concatenate([var[:n], np.einsum("ij,ijk,ik->i", X[te], cov, X[te]) + r])
                rows[name] = pred[te]
                z = np.abs(y[tr] - pred[:n])[BURN:] / np.sqrt(var[BURN:n])
                rows[f"{name}:sd"] = np.sqrt(var[te])
                rows[f"{name}:k"] = np.quantile(z, 0.9)
                if name == "static":
                    last, ewma = [], []
                    for i in range(te.start, te.stop):
                        seen = i if mode == "online" else n
                        res = y[:seen] - X[:seen] @ states[seen - 1]
                        last.append(res[-1])
                        ewma.append(pd.Series(res).ewm(halflife=HALFLIFE).mean().iloc[-1])
                    rows["static+last"] = pred[te] + last
                    rows["static+ewma"] = pred[te] + ewma
            for name, cls in (("last", LastValueBaseline), ("ewma", EwmaBaseline),
                              ("mean", MeanBaseline)):
                rows[name] = [cls().fit(None, y[: i if mode == "online" else n]).predict([0])[0]
                              for i in range(te.start, te.stop)]
            out.append(rows)
    table = pd.concat(out, ignore_index=True)

    scores, pairs = [], []
    for mode, g in table.groupby("mode", sort=False):
        for name in MODELS:
            row = {"mode": mode, "model": name,
                   "rmse": float(np.sqrt(np.mean((g["y"] - g[name]) ** 2)))}
            if f"{name}:sd" in g:
                for label, k in (("cover_gauss", Z90), ("cover_scaled", g[f"{name}:k"])):
                    half = k * g[f"{name}:sd"]
                    row[label] = interval_coverage(g["y"], g[name] - half, g[name] + half)
                    row[label.replace("cover", "half")] = float(np.median(half))
            scores.append(row)
        for a, b in PAIRS:
            pairs.append({"mode": mode, "a": a, "b": b,
                          **paired_block_bootstrap(g["y"], g[a], g[b], g["fold"])})
    return {"scores": pd.DataFrame(scores), "pairs": pd.DataFrame(pairs),
            "n_rides": len(y), "n_test": int((table["mode"] == "online").sum()),
            "folds": len(folds), "r": float(np.exp(theta["twin"][0])),
            "q": float(np.exp(theta["twin"][1]))}


def keep(rides: pd.DataFrame) -> pd.DataFrame:
    """The filters of the protocol, and nothing else."""
    ok = (rides["seconds"].ge(1200) & rides["hr"].between(90, 200)
          & rides["np_w"].between(50, 600))
    return rides[ok]


def reference_athlete() -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = ROOT / "demo" / "processed"
    s = pd.read_parquet(folder / "sessions.parquet")
    s = s[s["sport"].astype(str).str.lower().str.startswith(BIKE_SPORTS)]
    rides = pd.DataFrame({"time": s["start_time"], "hr": s["hr_mean"],
                          "seconds": s["duration_total_s"], "np_w": s["normalized_power"]})
    return keep(rides), pd.read_parquet(folder / "daily_load.parquet")


def cohort(cache: Path):
    """The athletes of `cli cohort`, by the same rule, with the three extra fields."""
    from src.evaluation.cohort import CohortCriteria, screen_cache
    from src.ingestion.opendata import read_summary
    from src.pipeline.orchestrator import build_daily_load

    for frames in screen_cache(cache, CohortCriteria()):
        path = next(iter(sorted(cache.glob(f"*{frames.uuid}*.zip"))))
        rows = [{"time": pd.Timestamp(r.date), "hr": r.metric("average_hr"),
                 "seconds": r.metric("workout_time"), "np_w": r.metric("coggan_np")}
                for r in read_summary(path).rides
                if r.date is not None and str(r.sport or "").lower().startswith(BIKE_SPORTS)]
        rides = pd.DataFrame(rows).astype({"hr": float, "seconds": float, "np_w": float})
        yield frames.uuid, keep(rides), build_daily_load(frames.sessions)


def show(res: dict) -> None:
    print(f"{res['n_rides']} rides, {res['folds']} folds, {res['n_test']} rides predicted; "
          f"noise sd {res['r'] ** 0.5:.1f} %, drift sd over 28 days {(28 * res['q']) ** 0.5:.1f} %\n")
    print(res["scores"].round(3).to_string(index=False), "\n")
    print(res["pairs"].round(3).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "proposal")
    args = ap.parse_args()
    if args.cohort is None:
        show(evaluate(*reference_athlete()))
        return 0

    pairs, scores = [], []
    for uuid, rides, daily in cohort(args.cohort):
        res = evaluate(rides, daily) if len(rides) >= 60 else None
        print(f"{uuid[:8]} {len(rides):5d} rides "
              f"{'dropped (history too short)' if res is None else str(res['folds']) + ' folds'}",
              flush=True)
        if res is not None:
            pairs.append(res["pairs"].assign(uuid=uuid))
            scores.append(res["scores"].assign(uuid=uuid))
    pairs, scores = pd.concat(pairs), pd.concat(scores)
    pairs.to_parquet(args.out / "cohort_pairs.parquet", index=False)
    scores.to_parquet(args.out / "cohort_scores.parquet", index=False)
    rows = []
    for (mode, a, b), g in pairs.groupby(["mode", "a", "b"], sort=False):
        won = int((g["skill"] > 0).sum())
        rows.append({"mode": mode, "a": a, "b": b, "athletes": len(g), "median": g["skill"].median(),
                     "q1": g["skill"].quantile(0.25), "q3": g["skill"].quantile(0.75),
                     "gain>0": won, "CI>0": int((g["ci_low"] > 0).sum()),
                     "CI<0": int((g["ci_high"] < 0).sum()),
                     "p_sign": binomtest(won, len(g)).pvalue})
    print("\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    print("\n" + scores.groupby(["mode", "model"], sort=False).median(numeric_only=True)
          .round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
