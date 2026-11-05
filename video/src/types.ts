// Forme de public/data.json, ecrit par video/export_data.py.

export type Data = {
  signal: {
    n_sessions: number;
    weeks: string[];
    bike: number[];
    run: number[];
    other: number[];
    envelope_dates: string[];
    envelope_w: number[];
    trimp_check: {n: number; r: number};
  };
  twin: {weeks: string[]; tau1: number; tau2: number; fitness: number[]; fatigue: number[]};
  first_answer: {variants: {label: string; r2_in: number; r2_out: number}[]};
  cohort: {
    athletes: number;
    helps: number;
    hurts: number;
    p_sign: number;
    skill: number[];
    ci_low: number[];
    ci_high: number[];
  };
  plan: {
    days: {day: string; type: string; trimp: number}[];
    total: number;
    previous: number;
    verdict: {detected: boolean; skill: number; ci_low: number; ci_high: number; folds: number};
  };
  dispersion: {sigma: number; low: number; high: number};
};
