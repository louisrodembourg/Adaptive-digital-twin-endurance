"""
Donnees de la video de demonstration (video/, rendue avec Remotion).

La video n'affiche rien qu'on ne lui donne : charges, enveloppe, courbes de
forme, cohorte et plan sortent des artefacts du depot et des fonctions qui les
publient, jamais d'une seconde estimation. Remotion ne fait que les animer.

Lit l'instantane `demo/processed` (donnees reelles figees, GoldenCheetah
OpenData) et ecrit `video/public/data.json`.

    python video/export_data.py
    cd video && npm ci && npm run render
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.config import load_params  # noqa: E402
from src.evaluation.cohort import summarise_cohort  # noqa: E402
from src.evaluation.report import BIKE_SPORTS, BIKE_TARGET_COLUMN  # noqa: E402
from src.layer_a_signal.envelope import EnvelopeSpec, rolling_envelope  # noqa: E402
from src.layer_b_twin.load_model import compute_load_curves  # noqa: E402
from src.layer_c_planner.dose_response import assess_dose_response  # noqa: E402
from src.layer_c_planner.optimizer import StimulusTarget, optimize_week  # noqa: E402
from src.layer_c_planner.safety_valve import check_safety_constraints  # noqa: E402

SNAPSHOT = RACINE / "demo" / "processed"
SORTIE = RACINE / "video" / "public" / "data.json"

# Semaine affichee : fixee pour que la video ne change pas avec la date du rendu.
SEMAINE = date(2026, 11, 9)


def lire(nom: str) -> pd.DataFrame:
    return pd.read_parquet(SNAPSHOT / nom)


def signal(sessions: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Charge hebdomadaire par discipline et enveloppe de puissance velo (42 j)."""
    velo = sessions[sessions["sport"].astype(str).str.lower().str.startswith(BIKE_SPORTS)]
    obs = velo[["date", BIKE_TARGET_COLUMN]].dropna().rename(columns={BIKE_TARGET_COLUMN: "pi"})
    env = rolling_envelope(obs, EnvelopeSpec("pi", 42), calendar="daily").dropna(subset=["pi_env42"])
    debut, fin = env["date"].min(), env["date"].max()
    jours = daily.assign(date=pd.to_datetime(daily["date"]))
    jours = jours[(jours["date"] >= debut) & (jours["date"] <= fin)].set_index("date")
    semaines = jours[["trimp_bike", "trimp_run", "trimp_other"]].resample("W-MON").sum()
    # Recoupement du TRIMP contre l'implementation de GoldenCheetah (README).
    paire = sessions[["trimp", "trimp_reference"]].apply(pd.to_numeric, errors="coerce").dropna()
    return {
        "n_sessions": len(sessions),
        "bike_share": float(daily["trimp_bike"].sum() / daily["trimp"].sum()),
        "weeks": [d.date().isoformat() for d in semaines.index],
        "bike": semaines["trimp_bike"].round(1).tolist(),
        "run": semaines["trimp_run"].round(1).tolist(),
        "other": semaines["trimp_other"].round(1).tolist(),
        "envelope_dates": [d.date().isoformat() for d in pd.to_datetime(env["date"])],
        "envelope_w": env["pi_env42"].round(1).tolist(),
        "trimp_check": {"n": len(paire), "r": float(paire.corr().iloc[0, 1])},
    }


def jumeau(daily: pd.DataFrame, debut: str, fin: str) -> dict:
    """Fitness et fatigue de la charge velo, constantes de la variante validee (42/12)."""
    courbes = compute_load_curves(daily, tau1=42.0, tau2=12.0, trimp_column="trimp_bike")
    cadre = pd.DataFrame({"fitness": courbes.fitness, "fatigue": courbes.fatigue}, index=courbes.dates)
    cadre = cadre.loc[debut:fin].resample("W-MON").last()
    return {"weeks": [d.date().isoformat() for d in cadre.index], "tau1": 42, "tau2": 12,
            "fitness": cadre["fitness"].round(1).tolist(), "fatigue": cadre["fatigue"].round(1).tolist()}


def premiere_reponse() -> dict:
    """La table du README : ajuster n'est pas predire (protocole par blocs)."""
    res = lire("evaluation_results.parquet")
    blocs = res[res["protocol"] == "blocs"].set_index("name")
    noms = {"persistance": "Persistence", "moyenne": "Predict the mean", "banister t42/12": "Banister"}
    return {"variants": [{"label": label, "r2_in": float(blocs.loc[nom, "r2_in"]),
                          "r2_out": float(blocs.loc[nom, "r2_out"])} for nom, label in noms.items()]}


def cohorte() -> dict:
    """Competence hors echantillon de chaque athlete, et le resume publie par le journal."""
    table = lire("cohort_replication.parquet")
    table = table[table["reference"] == "moyenne"].sort_values("skill").reset_index(drop=True)
    resume = summarise_cohort(table).iloc[0]
    return {"athletes": int(resume["athletes"]), "helps": int(resume["ic_exclut_zero_pour"]),
            "hurts": int(resume["ic_exclut_zero_contre"]), "p_sign": float(resume["p_signe"]),
            "skill": table["skill"].round(4).tolist(), "ci_low": table["ci_low"].round(4).tolist(),
            "ci_high": table["ci_high"].round(4).tolist()}


def plan(sessions: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Le plan de `cli plan`, par les memes appels, pour une semaine fixee."""
    velo = sessions[sessions["sport"].astype(str).str.lower().str.startswith(BIKE_SPORTS)]
    obs = velo[["date", BIKE_TARGET_COLUMN]].dropna().rename(columns={BIKE_TARGET_COLUMN: "pi"})
    verdict = assess_dose_response(obs, daily, load_column="trimp_bike")
    precedente = float(daily.assign(date=pd.to_datetime(daily["date"]))
                       .sort_values("date")["trimp"].tail(7).sum())
    semaine = optimize_week(check_safety_constraints(params=load_params()),
                            previous_week_trimp=precedente, week_start=SEMAINE,
                            objective="min_load", stimulus=StimulusTarget(min_key_sessions=2),
                            daily_load=daily, dose_response=verdict)
    return {"days": [{"day": j.day_name, "type": j.session_type, "trimp": float(j.trimp_estimated)}
                     for j in semaine.days],
            "total": float(semaine.total_trimp), "previous": precedente,
            "verdict": {"detected": verdict.detected, "skill": verdict.skill,
                        "ci_low": verdict.ci_low, "ci_high": verdict.ci_high, "folds": verdict.folds}}


def dispersion() -> dict:
    pool = lire("pooling_summary.parquet").set_index("parametre")
    ligne = pool.loc["sigma_k_net"]
    return {"sigma": float(ligne["mean"]), "low": float(ligne["hdi_3%"]), "high": float(ligne["hdi_97%"])}


def main() -> None:
    sessions = lire("sessions.parquet")
    daily = lire("daily_load.parquet")
    sig = signal(sessions, daily)
    donnees = {
        "signal": sig,
        "twin": jumeau(daily, sig["weeks"][0], sig["weeks"][-1]),
        "first_answer": premiere_reponse(),
        "cohort": cohorte(),
        "plan": plan(sessions, daily),
        "dispersion": dispersion(),
    }
    # Le plan relit les defauts de `cli plan` : s'il ne retrouve pas le verdict
    # publie, la video se tromperait sans que personne ne le voie.
    if np.isnan(donnees["plan"]["verdict"]["skill"]):
        sys.exit("verdict de dose-reponse indeterminable : la video n'a rien a montrer")
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(json.dumps(donnees, separators=(",", ":")))
    v = donnees["plan"]["verdict"]
    print(f"{SORTIE} : {sig['n_sessions']} seances, {len(sig['weeks'])} semaines, "
          f"{donnees['cohort']['athletes']} athletes, verdict {v['skill']:+.3f} "
          f"[{v['ci_low']:+.3f} · {v['ci_high']:+.3f}]")


if __name__ == "__main__":
    main()
