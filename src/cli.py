"""
Points d'entree en ligne de commande.

Ces commandes sont aussi le mode d'emploi du depot : elles reproduisent, a
partir d'un jeu de donnees public, chaque chiffre affiche par le tableau de
bord. C'est ce qui rend les resultats verifiables plutot que declaratifs.

    python -m src.cli fetch-athletes --critere course --keep 3
    python -m src.cli ingest    [--athlete UUID] [--limit N]
    python -m src.cli calibrate
    python -m src.cli state
    python -m src.cli evaluate  [--models chronos2,ttm] [--horizon 28]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

from .config import (
    Config,
    ConfigError,
    clear_config_cache,
    load_config,
    load_params,
)
from .evaluation import form as form_eval
from .evaluation.cohort import (
    CohortCriteria,
    detection_contrast,
    format_cohort,
    format_contrast,
    run_cohort,
    screen_cache,
    summarise_cohort,
)
from .evaluation.controls import (
    format_controls,
    run_cohort_controls,
    run_controls,
    summarise_cohort_controls,
    summarise_controls,
)
from .evaluation.foundation import SPECS, build_forecast_context, is_available, variant_name
from .evaluation.plan_rules import (
    evaluate_plan_rules,
    format_plan_rules,
    weekly_frame,
)
from .evaluation.readiness import assess_readiness, format_readiness
from .evaluation.report import (
    BIKE_SPORTS,
    BIKE_TARGET_COLUMN,
    evaluate_by_duration,
    evaluate_results,
    format_durations,
    format_pairs,
    format_report,
    load_ablation_pairs,
    paired_table,
    results_table,
)
from .evaluation.responders import (
    AT_SIGNUP,
    NEEDS_HISTORY,
    athlete_features,
    correlation_table,
    format_correlations,
    format_separations,
    label_response,
    loo_separation,
)
from .evaluation.sensitivity import (
    detectability_curve,
    format_detectability,
)
from .evaluation.validation import horizon_splits
from .ingestion.opendata import (
    OpenDataClient,
    ScreeningCriteria,
    read_summary,
)
from .ingestion.opendata import (
    evaluate_athlete as evaluate_screening,
)
from .layer_a_signal.envelope import EnvelopeSpec, rolling_envelope
from .layer_b_twin.form import read_form, rides_from_sessions
from .layer_c_planner.dose_response import assess_dose_response
from .layer_c_planner.optimizer import StimulusTarget, optimize_week
from .layer_c_planner.safety_valve import check_safety_constraints
from .pipeline.orchestrator import (
    OpenDataSpec,
    build_daily_load,
    load_calibration,
    load_daily_load,
    load_perf_observations,
    load_sessions,
    provenance_of,
    run_pipeline,
)


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


# ── ingest ────────────────────────────────────────────────────────────────

def cmd_ingest(args, cfg: Config) -> int:
    uuid = args.athlete or cfg.data_source.athlete_ref
    if not uuid:
        print("Aucun athlete : passer --athlete ou renseigner data_source.athlete_ref.",
              file=sys.stderr)
        return 2

    print(f"Ingestion de {uuid}" + (f" (limite {args.limit})" if args.limit else ""))

    def progress(n, ref):
        if n % 25 == 0:
            print(f"  {n} seances traitees ({ref})", flush=True)

    report = run_pipeline(OpenDataSpec(uuid), cfg, limit=args.limit,
                          resume=not args.rebuild, progress=progress)
    print(f"\n{report}")

    sessions = load_sessions(cfg)
    if sessions.empty:
        print("Aucune seance enregistree.", file=sys.stderr)
        return 1

    daily = load_daily_load(cfg)
    obs = load_perf_observations(cfg)
    print(f"\n  sessions.parquet          {len(sessions):5d} seances")
    print(f"  daily_load.parquet        {len(daily):5d} jours de calendrier")
    print(f"  perf_observations.parquet {len(obs):5d} observations")
    print(f"\n  {provenance_of(sessions).banner}")
    return 0


# ── calibrate ─────────────────────────────────────────────────────────────

def cmd_calibrate(args, cfg: Config) -> int:
    """
    Reporte dans params.yaml ce que l'historique a permis d'estimer.

    FC max et FC repos restaient a 205 et 65, annotees « a calibrer », alors
    que tout le TRIMP en depend. Le chrono de reference remplace les deux
    constantes qui encodaient un objectif personnel.
    """
    calib = load_calibration(cfg)
    if calib is None:
        print("Aucune calibration : lancer `cli ingest` d'abord.", file=sys.stderr)
        return 1

    from .layer_a_signal.performance import ReferenceCurve

    curve = ReferenceCurve.from_dict(calib["reference_curve"])
    reference_time = curve.time_for_distance(cfg.goal.distance_m)

    print(f"Athlete {calib['athlete_id']} — {calib['n_sessions']} seances")
    print(f"  FC max estimee  : {_fmt(calib['hr_max_estimated'])} bpm")
    print(f"  FC repos estimee: {_fmt(calib['hr_rest_estimated'])} bpm")
    print(f"  courbe          : exposant {curve.exponent:.4f}, R2 {curve.r_squared:.4f}")
    print(f"  {cfg.goal.event} predit : {_hms(reference_time)}")
    print(f"  objectif a -{cfg.goal.improvement_pct:g}% : "
          f"{_hms(reference_time * (1 - cfg.goal.improvement_pct / 100))}")

    if args.dry_run:
        print("\n(--dry-run : params.yaml inchange)")
        return 0

    _patch_params_yaml(cfg, calib, reference_time)
    clear_config_cache()
    print("\nparams.yaml mis a jour.")
    return 0


def _patch_params_yaml(cfg: Config, calib: dict, reference_time_s: float) -> None:
    """
    Edition ciblee du YAML, ligne par ligne.

    On ne le reserialise pas : les commentaires expliquent l'origine de chaque
    seuil et valent mieux que la commodite d'un yaml.dump.
    """
    path = cfg.source_path
    lines = path.read_text(encoding="utf-8").splitlines()
    updates = {
        "  hr_max:": f"  hr_max: {calib['hr_max_estimated']:.0f}",
        "  hr_rest:": f"  hr_rest: {calib['hr_rest_estimated']:.0f}",
        "  reference_time_s:": f"  reference_time_s: {reference_time_s:.0f}",
    }
    seen: set[str] = set()
    out = []
    for line in lines:
        key = next((k for k in updates if line.startswith(k) and k not in seen), None)
        if key:
            comment = line.split("#", 1)
            suffix = f"  # {comment[1].strip()}" if len(comment) > 1 else ""
            out.append(updates[key] + (suffix if "estime" in suffix or "null" in suffix else ""))
            seen.add(key)
        else:
            out.append(line)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ── state ─────────────────────────────────────────────────────────────────

def cmd_state(args, cfg: Config) -> int:
    sessions = load_sessions(cfg)
    if sessions.empty:
        print("Aucune donnee. Lancer `cli ingest`.", file=sys.stderr)
        return 1

    daily = load_daily_load(cfg)
    obs = load_perf_observations(cfg)
    prov = provenance_of(sessions)

    print(f"Provenance : {prov.banner}")
    print(f"Periode    : {daily['date'].min():%Y-%m-%d} -> {daily['date'].max():%Y-%m-%d} "
          f"({len(daily)} jours)")
    print(f"Charge     : TRIMP median {daily['trimp'].median():.1f}, "
          f"max {daily['trimp'].max():.1f}, "
          f"{(daily['trimp'] == 0).mean():.0%} de jours sans seance")

    by_sport = sessions["sport"].value_counts()
    print(f"Disciplines: {', '.join(f'{k} {v}' for k, v in by_sport.head(5).items())}")

    if not obs.empty:
        clean = obs[obs["quality_flags"] == ""]
        print(f"\nObservations de performance : {len(obs)} dont {len(clean)} sans reserve")
        print(f"  index median {obs['perf_index'].median():.3f}, "
              f"max {obs['perf_index'].max():.3f}")
    else:
        print("\nAucune observation de performance — le modele ne peut pas etre ajuste.")

    # L'echelle de maturite : quelles capacites sont disponibles aujourd'hui,
    # et ce qui manque aux autres. Sans elle, un athlete recent lit « aucune
    # observation de performance » sans savoir si c'est normal ni pour
    # combien de temps encore.
    lowered = sessions["sport"].astype(str).str.lower()
    bike = sessions[lowered.str.startswith(BIKE_SPORTS)]
    power = (bike[["date", BIKE_TARGET_COLUMN]].dropna()
             .rename(columns={BIKE_TARGET_COLUMN: "pi"})
             if BIKE_TARGET_COLUMN in sessions.columns else pd.DataFrame())
    print()
    print(format_readiness(assess_readiness(
        daily, power, cohort=cfg.paths.processed / COHORT_FILE)))

    ref = pd.to_numeric(sessions.get("trimp_reference"), errors="coerce")
    ours = pd.to_numeric(sessions.get("trimp"), errors="coerce")
    both = pd.DataFrame({"a": ours, "b": ref}).dropna()
    if len(both) > 20:
        rho = both["a"].corr(both["b"], method="spearman")
        print(f"\nTRIMP recoupe contre GoldenCheetah sur {len(both)} seances : rho = {rho:.3f}")
    return 0


# ── evaluate ──────────────────────────────────────────────────────────────

RESULTS_FILE = "evaluation_results.parquet"
ABLATION_FILE = "evaluation_ablation.parquet"
PROVENANCE_FILE = "evaluation_provenance.json"
DURATIONS_FILE = "evaluation_durations.parquet"
FLOORS_FILE = "evaluation_detectability.parquet"
DURATION_PAIRS_FILE = "evaluation_duration_pairs.parquet"
COHORT_FILE = "cohort_replication.parquet"
CONTROLS_FILE = "evaluation_controls.parquet"
COHORT_CONTROLS_FILE = "cohort_controls.parquet"
FORM_FILE = "form_rides.parquet"
COHORT_FORM_FILE = "cohort_form.parquet"
COHORT_FORM_SCORES_FILE = "cohort_form_scores.parquet"
COHORT_FORM_ALERTS_FILE = "cohort_form_alerts.parquet"
DEFAULT_ENVELOPE_WINDOW_DAYS = 42
POOLING_FILE = "pooling_summary.parquet"
POOLING_EFFECTS_FILE = "pooling_effects.parquet"
PLAN_RULES_FILE = "plan_rules.parquet"
RESPONDERS_FILE = "responders_features.parquet"
RESPONDERS_CORR_FILE = "responders_correlations.parquet"


def _package_versions(models: tuple[str, ...]) -> dict[str, str]:
    """
    Versions exactes des paquets ayant produit les chiffres.

    Un score de modele de fondation n'est reproductible qu'a version de
    paquet et revision de poids donnees : les deux bougent plus vite que ce
    depot, et un chiffre sans sa version n'est pas verifiable.
    """
    wanted = {"chronos2": "chronos-forecasting", "tabpfn-ts": "tabpfn-time-series",
              "ttm": "granite-tsfm"}
    out = {}
    for name in ["torch", *[wanted[m] for m in models if m in wanted]]:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "absent"
    return out



def _evaluate_bike_target(sessions, daily, tau, horizon_days, min_train_days, spec):
    """
    Confronte la charge velo a une performance velo.

    C'est le seul appariement du depot ou la discipline qui porte la charge
    est celle dont on mesure la performance. Il sert aussi de controle de
    validite discriminante : la charge de COURSE ne doit PAS predire une
    puissance en velo, et si elle le faisait, ce serait le signe d'une fuite
    dans l'alignement des dates, pas d'un transfert physiologique.
    """
    if sessions.empty or BIKE_TARGET_COLUMN not in sessions.columns:
        return None, None
    lowered = sessions["sport"].astype(str).str.lower()
    bike = sessions[lowered.str.startswith(BIKE_SPORTS)]
    source = (bike[["date", BIKE_TARGET_COLUMN]].dropna()
              .rename(columns={BIKE_TARGET_COLUMN: "pi"}))
    if len(source) < 40:
        return None, None

    context = build_forecast_context(source, daily, "pi",
                                     window_days=spec.window_days,
                                     min_periods=spec.min_periods)
    dense = (context.frame[[context.target_column]].dropna()
             .rename(columns={context.target_column: "perf"}).reset_index())
    splits = list(horizon_splits(dense["date"], horizon_days=horizon_days,
                                 min_train_days=min_train_days,
                                 step_days=horizon_days))
    if not splits:
        return None, None
    results = evaluate_results(dense, daily, target="perf", taus=[tau], splits=splits)
    floors = detectability_curve(dense, daily, target="perf", tau1=tau[0],
                                 tau2=tau[1], horizon_days=horizon_days,
                                 min_train_days=min_train_days,
                                 column="trimp_bike")
    return results, floors

def cmd_evaluate(args, cfg: Config) -> int:
    daily = load_daily_load(cfg)
    obs = load_perf_observations(cfg)
    if daily.empty or obs.empty:
        print("Aucune donnee a evaluer. Lancer `cli ingest`.", file=sys.stderr)
        return 1

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    for model in models:
        if model not in SPECS:
            print(f"Modele inconnu : {model}. Connus : {', '.join(SPECS)}", file=sys.stderr)
            return 2
        if not is_available(model):
            print(f"{model} : paquet absent, variante non evaluee. "
                  f"Installer avec `pip install -e \".[tsfm]\"`.", file=sys.stderr)

    taus = [(42.0, 12.0), (60.0, 15.0)]
    source = obs[["date", "perf_index"]].rename(columns={"perf_index": "pi"})
    spec = EnvelopeSpec("pi", 42, min_periods=3)
    timings: dict = {}
    tables = []

    # Protocole 1 : celui du depot, inchange. Les references n'ont pas besoin
    # d'une grille journaliere, et ces lignes doivent rester reproductibles au
    # chiffre pres — toute derive ici signale une regression, pas un resultat.
    blocked = rolling_envelope(source, spec).rename(columns={spec.label: "perf"})
    t1 = results_table(evaluate_results(blocked, daily, target="perf", taus=taus))
    t1.insert(0, "protocol", "blocs")
    tables.append(t1)
    print("Protocole « blocs » — 4 plis positionnels sur "
          f"{len(blocked)} points d'enveloppe\n")
    print(format_report(t1))

    # Protocole 2 : horizon calendaire fixe sur la grille journaliere, le seul
    # ou « prevoir » veut dire quelque chose. C'est aussi le seul que les
    # modeles de fondation peuvent consommer.
    context = build_forecast_context(source, daily, "pi",
                                     window_days=spec.window_days,
                                     min_periods=spec.min_periods)
    dense = (context.frame[[context.target_column]]
             .dropna()
             .rename(columns={context.target_column: "perf"})
             .reset_index())
    splits = list(horizon_splits(dense["date"], horizon_days=args.horizon,
                                 min_train_days=args.min_train, step_days=args.horizon))
    results = evaluate_results(dense, daily, target="perf", taus=taus, context=context,
                               models=models, splits=splits, device=args.device,
                               timings=timings)
    t2 = results_table(results)
    t2.insert(0, "protocol", f"horizon {args.horizon}j")
    tables.append(t2)
    print(f"\n\nProtocole « horizon {args.horizon}j » — {len(splits)} plis, "
          f"{len(dense)} jours d'enveloppe definie\n")
    print(format_report(t2))

    # L'ablation est l'experience : chaque modele est compare a lui-meme prive
    # de la charge, puis a la persistance. Un ecart de R2 agrege ne suffit pas
    # a affirmer un gain, d'ou l'intervalle apparie.
    pairs = load_ablation_pairs(*taus[0])
    for model in models:
        if model in SPECS and is_available(model):
            with_cov, without = variant_name(model, True), variant_name(model, False)
            pairs += [(with_cov, without), (with_cov, "persistance")]
    ablation = paired_table(results, pairs)
    if not ablation.empty:
        print("\n\nComparaisons appariees — bootstrap par blocs sur les plis\n")
        print(format_pairs(ablation))
        ablation = ablation.assign(cible="course")

    # Protocole 3 : une enveloppe PAR DUREE d'effort. `perf_index` prend un
    # maximum sur les durees avant que l'enveloppe en reprenne un sur 42
    # jours ; separer les durees est la seule facon de voir si une
    # dose-reponse existe sur l'une d'elles sans exister sur le scalaire.
    durations, duration_pairs = evaluate_by_duration(
        obs, daily, taus=[taus[0]], horizon_days=args.horizon,
        min_train_days=args.min_train, window_days=spec.window_days,
        min_periods=spec.min_periods)
    if not durations.empty:
        print("\n\nProtocole « par duree » — enveloppe de chaque plafond, "
              f"horizon {args.horizon}j\n")
        print(format_durations(durations))
        durations.to_parquet(cfg.paths.processed / DURATIONS_FILE, index=False)
        if not duration_pairs.empty:
            print("\n\nCharge specifique contre persistance, duree par duree\n")
            print(format_pairs(duration_pairs))
            duration_pairs.to_parquet(
                cfg.paths.processed / DURATION_PAIRS_FILE, index=False)

    # Protocole 4 : le plancher de detectabilite. Il ne mesure pas l'athlete,
    # il mesure le protocole — quel effet celui-ci saurait voir. Sans ce
    # nombre, « on n'a rien trouve » et « il n'y a rien » sont
    # indistinguables, et c'est le premier reproche a faire au resultat nul.
    floors = detectability_curve(dense, daily, target="perf", tau1=taus[0][0],
                                 tau2=taus[0][1], horizon_days=args.horizon,
                                 min_train_days=args.min_train)
    if not floors.empty:
        print("\n\nPlancher de detectabilite — effet de charge SYNTHETIQUE "
              "ajoute a l'enveloppe reelle\n")
        print(format_detectability(floors))
        floors = floors.assign(cible="course")

    # Protocole 5 : la CIBLE VELO. C'est l'appariement que le depot n'avait
    # jamais fait — 68,5 % de la charge est cycliste, et la puissance critique
    # du velo est mesuree depuis 2016 (417 observations de `cp20_w`, espacees
    # de deux jours medians) sans jamais avoir servi de cible, parce que
    # `build_perf_observations` filtre sur `is_run`.
    bike_results, bike_floors = _evaluate_bike_target(
        load_sessions(cfg), daily, taus[0], args.horizon, args.min_train, spec)
    if bike_results is not None:
        t5 = results_table(bike_results)
        t5.insert(0, "protocol", "cible velo cp20")
        tables.append(t5)
        print("\n\nProtocole « cible velo » — enveloppe de cp20_w, "
              f"horizon {args.horizon}j\n")
        print(format_report(t5))
        bike_pairs = paired_table(bike_results, [
            (f"banister velo seul t{taus[0][0]:.0f}/{taus[0][1]:.0f}", other)
            for other in (f"banister t{taus[0][0]:.0f}/{taus[0][1]:.0f}",
                          f"banister course seule t{taus[0][0]:.0f}/{taus[0][1]:.0f}",
                          "moyenne", "persistance")
        ])
        if not bike_pairs.empty:
            print("\n\nCharge velo contre les autres, sur la cible velo\n")
            print(format_pairs(bike_pairs))
            ablation = pd.concat([ablation, bike_pairs.assign(cible="velo")],
                                 ignore_index=True)
        if bike_floors is not None and not bike_floors.empty:
            print("\n\nPlancher de detectabilite sur la cible velo\n")
            print(format_detectability(bike_floors))
            floors = pd.concat([floors, bike_floors.assign(cible="velo")],
                               ignore_index=True)

    # Les deux cibles sont ecrites ensemble, chacune portant sa colonne
    # `cible`. Elles l'etaient separement, et la cible velo ne l'etait pas du
    # tout : le tableau de bord n'affichait donc que le plancher de la cible
    # course — celui qui vaut 2 sigma contre la persistance, c'est-a-dire le
    # protocole le MOINS puissant du depot. Montrer le plus faible et taire le
    # plus fort est exactement l'inverse de ce que ces artefacts servent.
    if not floors.empty:
        floors.to_parquet(cfg.paths.processed / FLOORS_FILE, index=False)
    if not ablation.empty:
        ablation.to_parquet(cfg.paths.processed / ABLATION_FILE, index=False)

    table = pd.concat(tables, ignore_index=True)

    # `cross_validate` avale les exceptions d'un prediteur : une variante
    # cassee ressort en `folds = 0` avec des NaN partout, ce qui ressemble a un
    # resultat mesure. Le dire fort, et sortir en erreur, est la seule facon de
    # ne pas publier le silence d'un bug comme un constat.
    broken = table[table["folds"] == 0]["name"].tolist()
    if broken:
        print(f"\n\nAucun pli n'a abouti pour : {', '.join(broken)}. "
              "Ce n'est pas un resultat, c'est une panne.", file=sys.stderr)

    # Deux variantes qui n'ont pas couvert le meme nombre de plis ne sont pas
    # comparables ligne a ligne, meme si le tableau les range ensemble. Le dire
    # plutot que de laisser la colonne « plis » au lecteur attentif.
    for protocol, group in table[table["folds"] > 0].groupby("protocol"):
        counts = group.groupby("folds")["name"].apply(list)
        if len(counts) > 1:
            detail = " ; ".join(f"{n} pli(s) : {', '.join(names)}"
                                for n, names in counts.items())
            print(f"\nProtocole « {protocol} » — plis inegaux ({detail}). "
                  "Les scores ne portent pas sur les memes points.", file=sys.stderr)

    out = cfg.paths.processed / RESULTS_FILE
    table.to_parquet(out, index=False)

    provenance = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "packages": _package_versions(models),
        "models": {m: vars(SPECS[m]) for m in models if m in SPECS},
        "target": {"column": "pi", "window_days": spec.window_days,
                   "min_periods": spec.min_periods, **context.describe()},
        "protocols": {
            "blocs": {"n_splits": 5, "n_points": len(blocked)},
            f"horizon {args.horizon}j": {
                "horizon_days": args.horizon, "step_days": args.horizon,
                "min_train_days": args.min_train, "n_folds": len(splits),
                "n_points": len(dense),
            },
        },
        "latency_seconds": {
            name: {"calls": t.calls, "mean": round(t.mean_seconds, 3),
                   "horizons": t.horizons}
            for name, t in timings.items() if t.calls
        },
    }
    (cfg.paths.processed / PROVENANCE_FILE).write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n\nEcrit : {out}")
    print(f"Ecrit : {cfg.paths.processed / PROVENANCE_FILE}")
    return 1 if broken else 0


def _fmt(value) -> str:
    return f"{value:.0f}" if value is not None and np.isfinite(value) else "?"


def _hms(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 3600}h{s % 3600 // 60:02d}:{s % 60:02d}"


# ── point d'entree ────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    i = sub.add_parser("ingest", help="construire les artefacts depuis une source")
    i.add_argument("--athlete", help="UUID (defaut : data_source.athlete_ref)")
    i.add_argument("--limit", type=int, help="s'arreter apres N seances")
    i.add_argument("--rebuild", action="store_true", help="ignorer l'existant")
    i.set_defaults(func=cmd_ingest)

    c = sub.add_parser("calibrate", help="reporter les estimations dans params.yaml")
    c.add_argument("--dry-run", action="store_true")
    c.set_defaults(func=cmd_calibrate)

    t = sub.add_parser("state", help="resumer l'etat des donnees")
    t.set_defaults(func=cmd_state)

    e = sub.add_parser("evaluate", help="confronter chaque variante aux memes references")
    e.add_argument("--models", default="", help="modeles de fondation, separes par une virgule")
    e.add_argument("--horizon", type=int, default=28, help="horizon de prevision, en jours")
    e.add_argument("--min-train", type=int, default=180,
                   help="historique minimal avant le premier pli, en jours")
    e.add_argument("--device", default="cpu", help="cpu ou mps")
    e.set_defaults(func=cmd_evaluate)

    h = sub.add_parser("cohort", help="repliquer l'experience sur le cache d'athletes")
    h.add_argument("--horizon", type=int, default=28, help="horizon de prevision, en jours")
    h.add_argument("--min-train", type=int, default=180,
                   help="contexte minimal avant le premier pli, en jours")
    h.add_argument("--min-observations", type=int, default=60,
                   help="observations de puissance exigees d'un athlete")
    h.add_argument("--min-folds", type=int, default=8,
                   help="plis exiges pour qu'un athlete compte")
    h.set_defaults(func=cmd_cohort)

    pl = sub.add_parser("plan", help="proposer une semaine d'entrainement")
    pl.add_argument("--objective", default="min_load",
                    choices=["min_load", "max_specificity"],
                    help="charge minimale suffisante (defaut) ou specificite maximale")
    pl.add_argument("--week-start", default=None,
                    help="lundi de la semaine visee (AAAA-MM-JJ)")
    pl.add_argument("--previous-trimp", type=float, default=None,
                    help="charge de la semaine ecoulee (defaut : lue dans les donnees)")
    pl.add_argument("--key-sessions", type=int, default=2,
                    help="seances a specificite elevee exigees")
    pl.add_argument("--skip-dose-check", action="store_true",
                    help="ne pas mesurer la dose-reponse (plus rapide)")
    pl.set_defaults(func=cmd_plan)

    po = sub.add_parser("pool", help="ajuster le modele hierarchique sur la cohorte")
    po.add_argument("--draws", type=int, default=400, help="tirages conserves par chaine")
    po.add_argument("--tune", type=int, default=400, help="iterations d'adaptation")
    po.add_argument("--chains", type=int, default=4,
                    help="chaines ; quatre est le minimum recommande par PyMC")
    po.add_argument("--cores", type=int, default=1,
                    help="chaines en parallele ; 1 par defaut, le parallele plante sur ce graphe")
    po.add_argument("--stride", type=int, default=28,
                    help="un point d'enveloppe tous les N jours")
    po.add_argument("--fenetre", type=int, default=DEFAULT_ENVELOPE_WINDOW_DAYS,
                    help="fenetre du maximum glissant de l'enveloppe, en jours ; "
                         "une valeur differente de 42 ecrit des artefacts "
                         "distincts et ne remplace pas la mesure publiee")
    po.add_argument("--seed", type=int, default=0)
    po.add_argument("--decrire", action="store_true",
                    help="construire la cohorte, la decrire, et s'arreter sans "
                         "echantillonner ; rend en minutes les chiffres qui "
                         "caracterisent la cible, la ou l'ajustement demande "
                         "des heures")
    po.add_argument("--exclure", default="",
                    help="prefixes d'uuid a retirer de la cohorte, separes par "
                         "des virgules ; sert de controle quand un autre "
                         "reglage a deja ecarte des athletes et qu'on veut "
                         "distinguer son effet de celui de la composition de "
                         "l'echantillon")
    po.add_argument("--progression", action="store_true",
                    help="afficher la barre de progression de PyMC ; sans "
                         "elle un ajustement de plusieurs heures n'emet rien "
                         "et devient impossible a distinguer d'un blocage")
    po.set_defaults(func=cmd_pool)

    rp = sub.add_parser("responders",
                        help="qui repond, teste hors echantillon")
    rp.add_argument("--permutations", type=int, default=20000,
                    help="tirages du test de permutation des correlations")
    rp.set_defaults(func=cmd_responders)

    vp = sub.add_parser("validate-plan",
                        help="confronter les bornes du planificateur aux donnees")
    vp.set_defaults(func=cmd_validate_plan)

    co = sub.add_parser("controles",
                        help="controles negatifs : le resultat survit-il a un placebo ?")
    co.add_argument("--tirages", type=int, default=200,
                    help="placebos par famille")
    co.add_argument("--cohorte", action="store_true",
                    help="chez chaque athlete du cache plutot que chez "
                         "l'athlete de reference ; compter --tirages 40")
    co.add_argument("--seed", type=int, default=0)
    co.set_defaults(func=cmd_controles)

    fo = sub.add_parser("form", help="la forme lue a chaque sortie, et ce qu'elle vaut")
    fo.add_argument("--cohorte", action="store_true",
                    help="mesurer sur les athletes du cache (environ 10 min avec 20 placebos)")
    fo.add_argument("--placebos", type=int, default=20,
                    help="cohortes placebo, avec --cohorte")
    fo.add_argument("--processus", type=int, default=2, help="athletes traites en parallele")
    fo.add_argument("--sorties", type=int, default=5, help="dernieres sorties a afficher")
    fo.set_defaults(func=cmd_form)

    fa = sub.add_parser("fetch-athletes",
                        help="telecharger des archives pour elargir la cohorte")
    fa.add_argument("--n", type=int, default=300,
                    help="candidats a examiner dans le listing OSF")
    fa.add_argument("--max-new", type=int, default=80,
                    help="plafond de telechargements effectifs")
    fa.add_argument("--max-size", type=float, default=60.0,
                    help="taille maximale d'une archive, en Mo")
    fa.add_argument("--min-observations", type=int, default=60,
                    help="observations de puissance exigees pour etre eligible")
    fa.add_argument("--critere", choices=("velo", "course"), default="velo",
                    help="velo : puissance, pour la cohorte ; course : "
                         "historique de course, pour choisir un sujet")
    fa.add_argument("--keep", type=int,
                    help="s'arreter apres N athletes retenus")
    fa.add_argument("--min-runs", type=int, default=100,
                    help="--critere course : courses exigees")
    fa.add_argument("--min-span-days", type=int, default=300,
                    help="--critere course : etendue d'historique exigee")
    fa.add_argument("--min-hr-coverage", type=float, default=0.85,
                    help="--critere course : couverture cardiaque exigee")
    fa.set_defaults(func=cmd_fetch_athletes)
    return p



def cmd_cohort(args, cfg: Config) -> int:
    """
    Rejoue l'experience de la cible velo sur les athletes du cache.

    Un resultat sur un athlete est une anecdote. Ce qui compte ici n'est pas
    la moyenne des competences — elle melangerait des historiques tres
    inegaux — mais la DISTRIBUTION : combien d'athletes voient l'effet, chez
    combien l'intervalle exclut zero, et dans quel sens se trompent les
    autres.
    """
    criteria = CohortCriteria(min_power_observations=args.min_observations,
                              min_folds=args.min_folds)
    table = run_cohort(cfg.paths.cache / "opendata", criteria,
                       horizon_days=args.horizon, min_train_days=args.min_train)
    if table.empty:
        print("Aucun athlete du cache ne peut porter l'experience. "
              "Lancer `cli fetch-athletes --critere course` puis "
              "`cli ingest`.", file=sys.stderr)
        return 1

    summary = summarise_cohort(table)
    print("Replication sur la cohorte — cible velo, "
          f"horizon {args.horizon}j\n")
    print(format_cohort(table, summary))
    print("\n\nHeterogeneite reelle, ou defaut de mesure ?\n")
    print(format_contrast(detection_contrast(table)))

    # La charge employee ici est celle de GoldenCheetah, pas celle que
    # `features.py` calcule : le dire a cote des chiffres, pas seulement dans
    # la docstring du module.
    print("\n\nCharge : `trimp_points` des resumes GoldenCheetah, correlee a "
          "0,982 avec le TRIMP\ndu depot chez l'athlete de reference (0,984 sur "
          "le velo), pour un rapport median\nde 0,938. Suffisant pour une "
          "replication, insuffisant pour publier un coefficient.")

    table.to_parquet(cfg.paths.processed / COHORT_FILE, index=False)
    print(f"\nEcrit : {cfg.paths.processed / COHORT_FILE}")
    return 0



def cmd_controles(args, cfg: Config) -> int:
    """
    Confronte le resultat principal a des placebos.

    Une enveloppe est un maximum glissant : rouler plus souvent la releve sans
    que la forme bouge. Tant que ce controle n'etait pas fait, rien ne disait
    quelle part du gain de la charge etait de l'arithmetique.
    """
    if args.cohorte:
        table = run_cohort_controls(screen_cache(cfg.paths.cache / "opendata"),
                                    n_placebos=args.tirages, seed=args.seed)
        if table.empty:
            print("Aucun athlete du cache ne peut porter l'experience. "
                  "Lancer `cli fetch-athletes`.", file=sys.stderr)
            return 1
        print("Controles negatifs sur la cohorte — cible velo\n")
        print(summarise_cohort_controls(table).to_string(index=False))
        path = cfg.paths.processed / COHORT_CONTROLS_FILE
    else:
        sessions, daily = load_sessions(cfg), load_daily_load(cfg)
        if sessions.empty or daily.empty:
            print("Aucune donnee a controler. Lancer `cli ingest`.", file=sys.stderr)
            return 1
        lowered = sessions["sport"].astype(str).str.lower()
        bike = sessions[lowered.str.startswith(BIKE_SPORTS)]
        table = run_controls(bike, daily, value_column=BIKE_TARGET_COLUMN,
                             n_placebos=args.tirages, seed=args.seed)
        print("Controles negatifs — charge velo contre « predire la moyenne »\n")
        print(format_controls(table, summarise_controls(table)))
        if table.empty:
            return 1
        path = cfg.paths.processed / CONTROLS_FILE
    table.to_parquet(path, index=False)
    print(f"\nEcrit : {path}")
    return 0


def cmd_form(args, cfg: Config) -> int:
    """
    « A ce coeur et cette duree, que devait-il produire ? », a chaque sortie.

    La lecture de l'athlete ne coute qu'une seconde ; la mesure sur la cohorte,
    avec ses placebos, est a part parce qu'elle prend des minutes.
    """
    if args.cohorte:
        return _form_cohort(args, cfg)

    sessions = load_sessions(cfg)
    reading = read_form(rides_from_sessions(sessions))
    if reading is None:
        need = load_params()["form"]["min_rides"]
        print(f"Je ne peux pas encore lire la forme : il faut {need} sorties velo d'au "
              "moins 20 min avec puissance et frequence cardiaque.", file=sys.stderr)
        return 1

    last = reading.rides.iloc[-1]
    print(f"Forme au {last['time']:%d/%m/%Y} : {reading.watts:.0f} W attendus pour une heure "
          f"a {reading.hr_ref:.0f} bpm [{last['form_low_w']:.0f} · {last['form_high_w']:.0f}]")
    print(form_trend(reading))
    print(f"\nLes {args.sorties} dernieres sorties\n")
    print(f"{'date':<12}{'FC':>5}{'duree':>8}{'produit':>10}{'attendu':>10}   {'intervalle 90 %':<17}")
    for ride in reading.rides.tail(args.sorties).itertuples():
        outside = "" if ride.low_w <= ride.np_w <= ride.high_w else "   hors intervalle"
        print(f"{ride.time:%d/%m/%Y}{ride.hr:>7.0f}{ride.seconds / 60:>5.0f} min"
              f"{ride.np_w:>8.0f} W{ride.expected_w:>8.0f} W   "
              f"{ride.low_w:.0f} a {ride.high_w:.0f} W{outside}")
    print(f"\nUne sortie seule dit peu : elle s'ecarte couramment de {reading.noise_pct:.0f} %. "
          "La chaleur, la\nderive cardiaque ou un capteur peuvent passer pour de la forme.")
    path = cfg.paths.processed / FORM_FILE
    reading.rides.to_parquet(path, index=False)
    print(f"\nEcrit : {path}")
    return 0


def form_trend(reading) -> str:
    """
    La tendance sur quatre semaines. Une alerte n'est annoncee que dans un sens
    que la cohorte a valide : voir `validated_alerts` dans params.yaml.
    """
    if reading.change_pct is None:
        return ("Tendance : trop peu de sorties sur "
                f"{reading.lookback_days} jours pour en parler.")
    p = load_params()["form"]
    drop = reading.p_drop
    side, sure = ("baisse", drop) if drop >= 0.5 else ("hausse", 1 - drop)
    line = f"Tendance sur {reading.lookback_days} jours : {reading.change_pct:+.1f} %"
    if sure < p["alert_probability"]:
        return f"{line}, {side} probable a {sure:.0%} — trop peu pour conclure."
    if side in p["validated_alerts"]:
        return f"{line}. {side.capitalize()} etablie ({sure:.0%} selon le modele)."
    return (f"{line}. A surveiller, sans alerte : les annonces de {side} n'ont pas "
            "encore ete assez testees.")


def _form_cohort(args, cfg: Config) -> int:
    res = form_eval.run(form_eval.cohort_rides(cfg.paths.cache / "opendata"),
                        n_placebos=args.placebos, workers=args.processus)
    if not res:
        print("Aucun athlete du cache ne peut porter l'experience. "
              "Lancer `cli fetch-athletes`.", file=sys.stderr)
        return 1
    print("Forme lue a chaque sortie, hors echantillon (protocole : docs/form_protocol.md)\n")
    print(form_eval.summarise_pairs(res["pairs"]).round(4).to_string(index=False))
    if args.placebos:
        print("\n\nSi l'ordre des sorties est melange\n")
        print(form_eval.summarise_placebos(res["pairs"]).round(3).to_string(index=False))
    print("\n\nLes alertes sont-elles confirmees par les 28 jours suivants ?\n")
    print(form_eval.summarise_alerts(res["alerts"]).round(3).to_string(index=False))
    for key, name in (("pairs", COHORT_FORM_FILE), ("scores", COHORT_FORM_SCORES_FILE),
                      ("alerts", COHORT_FORM_ALERTS_FILE)):
        res[key].to_parquet(cfg.paths.processed / name, index=False)
        print(f"{'Ecrit :' if key == 'pairs' else '       '} {cfg.paths.processed / name}")
    return 0


def _previous_week_trimp(daily: pd.DataFrame) -> float:
    """
    Charge des sept derniers jours connus.

    Le defaut historique de `optimize_week` etait 250.0, une constante sans
    rapport avec l'athlete. La lire dans les donnees est la seule facon que la
    progression hebdomadaire et le plancher de retention veuillent dire
    quelque chose.
    """
    if daily.empty or "trimp" not in daily.columns:
        return 0.0
    return float(daily.sort_values("date").tail(7)["trimp"].fillna(0.0).sum())


def cmd_plan(args, cfg: Config) -> int:
    """
    Propose une semaine d'entrainement, et dit ce qu'elle optimise.

    Le planificateur n'etait importe par rien — ni test, ni tableau de bord,
    ni commande. Cette sous-commande le rend atteignable, donc verifiable.
    """
    daily = load_daily_load(cfg)
    if daily.empty:
        print("Aucune charge a planifier. Lancer `cli ingest`.", file=sys.stderr)
        return 1

    week_start = (date.fromisoformat(args.week_start) if args.week_start
                  else date.today() + timedelta(days=7 - date.today().weekday()))
    previous = (args.previous_trimp if args.previous_trimp is not None
                else _previous_week_trimp(daily))

    # Le verdict de dose-reponse se mesure chez CET athlete, parce qu'il varie
    # d'un athlete a l'autre et qu'aucune variable connue a l'inscription ne
    # permet de le deviner.
    verdict = None
    if not args.skip_dose_check:
        sessions = load_sessions(cfg)
        lowered = sessions["sport"].astype(str).str.lower()
        bike = sessions[lowered.str.startswith(BIKE_SPORTS)]
        observations = (bike[["date", BIKE_TARGET_COLUMN]].dropna()
                        .rename(columns={BIKE_TARGET_COLUMN: "pi"}))
        verdict = assess_dose_response(observations, daily, load_column="trimp_bike")

    plan = optimize_week(
        check_safety_constraints(params=load_params()),
        previous_week_trimp=previous,
        week_start=week_start,
        objective=args.objective,
        stimulus=StimulusTarget(min_key_sessions=args.key_sessions),
        daily_load=daily,
        dose_response=verdict,
    )
    print(plan.summary())
    print()
    print(plan.xai_report())
    print(f"\nCharge de reference : {previous:.0f} TRIMP sur les sept derniers "
          "jours connus")
    return 0



def pooling_suffix(window_days: int, n_excluded: int, n_athletes: int) -> str:
    """
    Suffixe des artefacts de mise en commun, vide pour la mesure publiee.

    Tout reglage qui s'ecarte du protocole publie doit ecrire AILLEURS. Une
    fenetre reduite est une experience qui met en doute le resultat publie :
    si elle l'ecrasait, on perdrait ce qu'on cherche a comparer. Meme regle
    pour une cohorte amputee, qui sert de controle a cette experience.
    """
    parts = ""
    if window_days != DEFAULT_ENVELOPE_WINDOW_DAYS:
        parts += f"_f{window_days}"
    if n_excluded:
        parts += f"_n{n_athletes}"
    return parts


def cmd_pool(args, cfg: Config) -> int:
    """
    Ajuste le modele hierarchique sur les athletes du cache.

    Couteux : l'echantillonnage demande des dizaines de minutes, parce que le
    noyau de convolution se reconstruit a chaque evaluation du gradient et que
    tau est echantillonne. Les chaines tournent en SEQUENTIEL par defaut : en
    parallele, les processus fils de PyMC meurent sur ce graphe
    (`EOFError`) — un plantage silencieux vaut moins qu'une attente annoncee.
    """
    from .layer_b_twin.hierarchical import (
        CohortData,
        build_hierarchical_model,
        per_athlete_effects,
        prepare_athlete,
        summarise_pooling,
    )

    excluded = tuple(p.strip() for p in args.exclure.split(",") if p.strip())
    blocks, skipped = [], []
    for frames in screen_cache(cfg.paths.cache / "opendata",
                               CohortCriteria(min_folds=0)):
        if any(frames.uuid.startswith(prefix) for prefix in excluded):
            skipped.append(frames.uuid[:8])
            continue
        block = prepare_athlete(frames.uuid, build_daily_load(frames.sessions),
                                frames.power, stride_days=args.stride,
                                window_days=args.fenetre)
        if block is not None:
            blocks.append(block)
    data = CohortData(tuple(blocks), stride_days=args.stride)
    if excluded and len(skipped) != len(excluded):
        # Une exclusion qui ne retire rien rendrait le controle identique a
        # l'experience, et son artefact porterait quand meme un nom distinct :
        # le lecteur croirait comparer deux cohortes.
        print(f"{len(excluded)} prefixe(s) demande(s), {len(skipped)} "
              "retire(s) : au moins un ne correspond a aucun athlete du cache.",
              file=sys.stderr)
        return 1
    if data.n_athletes == 0:
        print("Aucun athlete exploitable dans le cache.", file=sys.stderr)
        return 1

    # `flush` explicite : redirige vers un fichier, stdout est tamponne par
    # blocs, et ces lignes restaient invisibles pendant tout l'echantillonnage
    # — soit quatorze heures lors de l'ajustement a fenetre reduite.
    print(data.describe(), flush=True)
    print(f"Enveloppe : maximum glissant sur {args.fenetre} jours.", flush=True)
    if skipped:
        print(f"Athlete(s) retire(s) a la demande : {', '.join(skipped)}.",
              flush=True)
    if args.decrire:
        # Decrire sans ajuster : la caracterisation de la cible est publiee,
        # donc elle doit etre reproductible sans payer quatorze heures
        # d'echantillonnage.
        return 0

    print(f"\nEchantillonnage : {args.chains} chaine(s) de {args.tune} + "
          f"{args.draws} iterations, en sequentiel. Comptez des dizaines de "
          "minutes.\n", flush=True)

    import pymc as pm

    model = build_hierarchical_model(data)
    with model:
        trace = pm.sample(draws=args.draws, tune=args.tune, chains=args.chains,
                          cores=args.cores, target_accept=0.9,
                          random_seed=args.seed,
                          progressbar=args.progression)

    summary = summarise_pooling(trace, data)
    effects = per_athlete_effects(trace, data)
    divergences = int(trace.sample_stats.diverging.sum())
    worst_rhat = float(summary["r_hat"].max())

    print(summary.to_string(index=False))
    print()
    print(effects.to_string(index=False))
    print(f"\nDivergences : {divergences} | r_hat maximal : {worst_rhat:.3f}")

    healthy = True
    if divergences:
        # Une divergence invalide la geometrie exploree : le dire, et ne pas
        # laisser lire le tableau comme un posterieur propre.
        print("Divergences : posterieur a ne pas interpreter tel quel — "
              "relancer avec un `target_accept` plus eleve.", file=sys.stderr)
        healthy = False
    if worst_rhat > 1.01:
        # Le seuil est celui que PyMC applique dans son propre avertissement.
        # Un parametre non converge rend sa ligne du tableau illisible, et
        # c'est precisement la ligne qu'on serait tente de citer.
        print(f"r_hat = {worst_rhat:.3f} > 1.01 : au moins un parametre n'a pas "
              "converge. Augmenter --chains ou --tune.", file=sys.stderr)
        healthy = False

    # Une fenetre non standard produit des artefacts SEPARES. Les constantes
    # de temps sortent serrees et incompatibles avec la litterature, et
    # l'hypothese est qu'elles apprennent en partie la fenetre de lissage :
    # l'experience qui le verifie doit donc pouvoir tourner sans effacer la
    # mesure publiee, qu'elle est precisement censee mettre en doute.
    suffix = pooling_suffix(args.fenetre, len(skipped), data.n_athletes)
    out = cfg.paths.processed / POOLING_FILE.replace(".parquet", f"{suffix}.parquet")
    out_effects = cfg.paths.processed / POOLING_EFFECTS_FILE.replace(
        ".parquet", f"{suffix}.parquet")
    summary.to_parquet(out, index=False)
    effects.to_parquet(out_effects, index=False)
    print(f"\nEcrit : {out}")
    return 0 if healthy else 1



def cmd_responders(args, cfg: Config) -> int:
    """
    Qui repond ? Pose hors echantillon, et non par la meilleure correlation.

    Chercher le predicteur le plus correle parmi douze puis le publier, c'est
    tester douze hypotheses et n'en declarer qu'une. La question devient donc :
    en retirant un athlete, les autres permettent-ils de dire s'il repond ?
    """
    cohorte_path = cfg.paths.processed / COHORT_FILE
    if not cohorte_path.exists():
        print(f"{COHORT_FILE} absent. Lancer `cli cohort`.", file=sys.stderr)
        return 1
    labels = label_response(pd.read_parquet(cohorte_path))
    if labels.empty:
        print("Aucun verdict de cohorte exploitable.", file=sys.stderr)
        return 1

    rows = []
    for athlete in screen_cache(cfg.paths.cache / "opendata",
                                CohortCriteria(min_folds=0)):
        features = athlete_features(athlete, build_daily_load(athlete.sessions))
        if features is not None:
            rows.append(features)
    if not rows:
        print("Aucun athlete exploitable dans le cache.", file=sys.stderr)
        return 1

    table = pd.DataFrame(rows).merge(labels, on="uuid", how="inner")
    if table.empty:
        print("Aucun athlete commun au cache et a la cohorte.", file=sys.stderr)
        return 1
    compte = table["groupe"].value_counts().to_dict()
    print(f"{len(table)} athlete(s) : {compte}\n")

    print("=== Separation hors echantillon (un athlete retire a la fois) ===\n")
    separations = [
        loo_separation(table, AT_SIGNUP, "connu au premier jour"),
        loo_separation(table, NEEDS_HISTORY, "derive de l'historique"),
        loo_separation(table, AT_SIGNUP + NEEDS_HISTORY, "tout"),
    ]
    print(format_separations(separations))

    print("\n\n=== Correlations de rang avec le gain, p permute ===\n")
    correlations = correlation_table(table, AT_SIGNUP + NEEDS_HISTORY,
                                     n_permutations=args.permutations)
    print(format_correlations(correlations))

    table.to_parquet(cfg.paths.processed / RESPONDERS_FILE, index=False)
    if not correlations.empty:
        correlations.to_parquet(cfg.paths.processed / RESPONDERS_CORR_FILE,
                                index=False)
    print(f"\nEcrit : {cfg.paths.processed / RESPONDERS_FILE}")

    # Une separation hors echantillon changerait ce que le systeme peut dire
    # au premier jour : elle merite d'etre annoncee, et son absence aussi.
    if any(s.separates for s in separations):
        print("\nUne famille de predicteurs separe les repondeurs — relire "
              "`docs/results.md` avant d'en tirer parti.", file=sys.stderr)
    return 0


def cmd_validate_plan(args, cfg: Config) -> int:
    """
    Confronte les bornes du planificateur a ce que les athletes ont fait.

    C'est la seule evaluation hors echantillon du planificateur du depot : il
    proposait des semaines sous des bornes issues de la litterature, et aucune
    n'avait jamais rencontre de donnees. Les seuils sont lus dans la
    configuration et dans `StimulusTarget`, jamais recopies ici.
    """
    planner = load_params().get("planner", {}) or {}
    acwr_upper = float(planner.get("acwr_upper_bound", 1.5))
    acwr_lower = float(planner.get("min_weekly_retention_pct", 80)) / 100.0
    max_consecutive = StimulusTarget().max_consecutive_training_days

    frames = []
    for athlete in screen_cache(cfg.paths.cache / "opendata",
                                CohortCriteria(min_folds=0)):
        week = weekly_frame(athlete.uuid, build_daily_load(athlete.sessions),
                            athlete.power)
        if not week.empty:
            frames.append(week)
    if not frames:
        print("Aucun athlete exploitable dans le cache. "
              "Lancer `cli fetch-athletes`.", file=sys.stderr)
        return 1

    weeks = pd.concat(frames, ignore_index=True)
    print(f"{weeks['uuid'].nunique()} athlete(s), {len(weeks)} semaine(s) "
          f"calendaire(s). Issue : meilleur effort et effort median de "
          f"[fin+7 ; fin+42] contre [fin-42 ; fin-7].")
    print(f"Bornes testees : ACWR <= {acwr_upper:g}, ACWR >= {acwr_lower:g}, "
          f"au plus {max_consecutive} jours consecutifs.\n")

    table = evaluate_plan_rules(weeks, acwr_upper=acwr_upper,
                                acwr_lower=acwr_lower,
                                max_consecutive=max_consecutive)
    if table.empty:
        print("Aucune regle comparable : pas assez de semaines de chaque cote.",
              file=sys.stderr)
        return 1
    print(format_plan_rules(table))
    table.to_parquet(cfg.paths.processed / PLAN_RULES_FILE, index=False)
    print(f"\nEcrit : {cfg.paths.processed / PLAN_RULES_FILE}")

    # Une regle contredite est une alerte, pas une ligne de tableau : le
    # planificateur l'applique encore, et continuer sans le dire serait
    # exactement le « plan degrade qui se lit comme un plan optimal » que ce
    # depot refuse.
    contredites = table[table["verdict"] == "contredite"]["regle"].unique()
    if len(contredites):
        print(f"\nRegle(s) contredite(s) par les donnees : "
              f"{', '.join(contredites)}.", file=sys.stderr)
    return 0


def cmd_fetch_athletes(args, cfg: Config) -> int:
    """
    Parcourt le catalogue, telecharge, et dit quelles archives sont utilisables.

    Un seul criblage, deux criteres. Il y en avait deux commandes, qui
    parcouraient le meme catalogue et telechargeaient de la meme facon en ne
    differant que par la condition d'acceptation — `--critere velo` juge une
    archive sur ses observations de puissance, ce que demande la cohorte, et
    `--critere course` sur son historique de course a pied, ce qui avait servi
    a choisir le sujet de demonstration. Deux chemins pour une meme passe de
    plusieurs centaines de telechargements finissaient par deriver l'un de
    l'autre.

    Reprenable : `fetch_athlete` saute ce qui est deja en cache avec le bon
    md5, donc relancer la commande ne retelecharge rien.
    """
    from .evaluation.cohort import CohortCriteria, summary_to_frames

    client = OpenDataClient(cache_dir=cfg.paths.cache, node=cfg.data_source.osf_node)
    cached_before = len(list(client.cache_dir.glob("*.zip")))
    print(f"{cached_before} archive(s) deja en cache. Critere « {args.critere} », "
          f"examen de {args.n} candidat(s), au plus {args.max_new} "
          f"telechargement(s).\n")

    if args.critere == "velo":
        criteria = CohortCriteria(min_power_observations=args.min_observations)

        def judge(remote, summary):
            """Eligible a la cohorte : assez de puissances, assez d'etendue."""
            frames = summary_to_frames(summary)
            if frames is None:
                return False, ""
            keeps = (len(frames.power) >= criteria.min_power_observations
                     and frames.span_days >= criteria.min_span_days)
            return keeps, (f"{len(frames.power):4d} puissances, "
                           f"{frames.span_days:5d} jours")
    else:
        screening = ScreeningCriteria(min_runs=args.min_runs,
                                      min_span_days=args.min_span_days,
                                      min_hr_coverage=args.min_hr_coverage)

        def judge(remote, summary):
            """Sujet de demonstration : historique de course long et cardio."""
            result = evaluate_screening(remote, summary, screening)
            detail = (f"{len(summary.runs):4d} courses "
                      f"({summary.hr_coverage:4.0%} FC), "
                      f"{summary.span_days:5d} jours")
            return result.passed, detail

    downloaded = eligible = examined = 0
    retenus: list[str] = []
    for remote in client.list_athletes(limit=args.n):
        if remote.size_mb > args.max_size:
            continue
        was_cached = client.cached_path(remote.uuid).exists()
        if not was_cached and downloaded >= args.max_new:
            break
        try:
            path = client.fetch_athlete(remote)
            keeps, detail = judge(remote, read_summary(path))
        except Exception as exc:
            # Une archive illisible est tracee et sautee : ne pas laisser un
            # fichier bancal interrompre une passe de plusieurs centaines.
            print(f"  {remote.uuid[:8]} ignore : {exc}", file=sys.stderr)
            continue

        examined += 1
        downloaded += 0 if was_cached else 1
        if keeps:
            eligible += 1
            retenus.append(remote.uuid)
            print(f"  RETENU  {remote.uuid[:8]}  {detail}", flush=True)
            if args.keep and eligible >= args.keep:
                break

    cached_after = len(list(client.cache_dir.glob("*.zip")))
    print(f"\n{examined} archive(s) examinee(s), {downloaded} telechargee(s), "
          f"{eligible} retenue(s).")
    print(f"Cache : {cached_before} -> {cached_after} archives.")
    if args.critere == "velo":
        print("\nRelancer `cli cohort` puis `cli pool` pour en tirer parti.")
    elif retenus:
        print(f"\nAjouter l'elu a {cfg.data_source.manifest}, puis `cli ingest` :")
        for uuid in retenus:
            print(f"  {uuid}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _configure_logging(args.verbose)
    try:
        return args.func(args, load_config())
    except ConfigError as exc:
        print(f"Configuration : {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrompu.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
