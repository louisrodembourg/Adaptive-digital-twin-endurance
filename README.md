# Adaptive Digital Twin — Endurance

[![CI](https://github.com/louisrodembourg/Adaptive-digital-twin-endurance/actions/workflows/ci.yml/badge.svg)](https://github.com/louisrodembourg/Adaptive-digital-twin-endurance/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Will training more make *this* athlete better? The twin reads their past
sessions, tests the question on months it has not seen, and plans the lightest
week that does the job.**

| the athlete gives | the twin answers |
|---|---|
| 917 past sessions | **Does load predict your power?** Yes for this athlete: better than their average by +0.339 [+0.055 · +0.524] |
| last week, 446 load points | **What should I do next week?** 360 points, two key sessions, one rest day, inside safety bounds |
| too little history | **"I can't tell yet"**, and how many days are missing |

Tested on **61 athletes** from a public dataset. Load predicts power for
**23** of them, where chance alone would flag about 5. For the others it does
not, and the twin says so. One limit up front: repeating the last measured
value still forecasts better than any model here.

<img src="docs/figures/presentation.webp" alt="30-second presentation: real training sessions, the textbook model failing on unseen months, the effect detected for 23 athletes against about 5 by chance, and the planned week" width="960">

<sub>The project in 30 seconds, drawn from the frozen real-data snapshot in `demo/processed`. The earlier 45 s video
is still rendered from `video/`; it predates the placebo controls and shows a claim since withdrawn.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/cohort_skill_dark.png">
  <img alt="Out-of-sample skill gain of the load model for each of 61 athletes, with 95 % intervals: load helps for 23, inconclusive for 33, below zero for 5. Placebos give 5 and 5." src="docs/figures/cohort_skill_light.png">
</picture>

<sub>Reproduce with `python docs/figures/make_figures.py`, from `python -m src.cli cohort` and
`python -m src.cli controles --cohorte --tirages 40`.</sub>

---

## Key results

| | result | evidence |
|---|---|---|
| **Load predicts performance** when matched to its discipline | bike load beats "predict the mean" by **+0.339** | 95 % CI [+0.055 · +0.524], 38 time-ordered folds |
| **It replicates** across athletes | **23 / 61** athletes with an interval excluding zero | sign test **p = 0.020** |
| **It survives placebos** | break the link between load and power, keep everything else: **5 / 61** athletes detected, never more than 10 | 80 placebo cohorts, p ≤ 0.024 for each kind |
| **Matching the discipline is what matters** | bike load beats running load on bike power by **+0.481** (median) | 14 / 35 in favour, **0 against**, p = 0.0001 |
| **The response is individual** | between-athlete dispersion **0.205** | 94 % HDI [+0.131 · +0.278], hierarchical model, 62 athletes |
| **A safety rule is validated on real data** | keeping ACWR ≥ 0.8 is followed by better efforts | 6,768 weeks; 37 of the 55 athletes who can be judged, p = 0.0145 |

Every number above is reproduced by a command on public data — see
[Quick start](#quick-start).

---

## The approach

The project started from a simple question and followed the evidence.

**1. Question.** The Banister fitness-fatigue model (1975) sits behind most
training platforms. Does it actually *predict* performance, out of sample?

**2. Build the measuring instrument first.** Before any model: time-ordered
cross-validation, baselines declared in advance (including "repeat the last
value"), a paired block bootstrap so every gap comes with an interval, and a
detectability floor so a null result says what effect it *could* have seen.

**3. First answer: no.** On a running target, Banister had the best in-sample
fit and the worst out-of-sample score — it memorised. Persistence won.

| variant | in-sample R² | out-of-sample R² |
|---|---:|---:|
| persistence (repeat the last value) | −0.023 | **+0.318** |
| predict the mean | 0.000 | −0.014 |
| Banister (fitness + fatigue) | **+0.107** | −0.090 |

**4. Diagnose instead of concluding.** Two design errors explained it:
- *the estimand* — the best effort of each session measures what the session
  was (intervals or recovery), not the athlete's capacity (autocorrelation
  −0.12). A 42-day rolling performance envelope fixes it (+0.93 on cycling);
- *the pairing* — 68.5 % of the load was **cycling**, set against a
  **running** speed.

**5. Fix and replicate.** Bike load against bike power: the load model beats
the mean, running load serves as a negative control and fails (as it should),
and the effect replicates on 61 athletes. It is also **heterogeneous**: detected
in 23, not in the other 38.

**6. Try to break it.** The target is a rolling maximum, so riding more often
raises it even if form never moves, and load rises too. Redistributing or
shifting the real powers keeps that arithmetic and destroys the physiology.
Result: the 95 % interval is too generous (5 to 8 % false detections instead
of 2.5 %), yet 23 detections stay far above the placebos' 3 to 5. The 5
athletes for whom load seemed *harmful* do not survive: placebos produce 5 as
well, so that claim is withdrawn.

**7. Turn the result into a product decision.** Because the dose-response is
individual, the planner does not maximise load. It searches for the
**minimum load** that delivers the requested stimulus, under safety bounds, and
reports the verdict measured *for the athlete in front of it*:

```
$ python -m src.cli plan
Ce plan cherche la charge la PLUS FAIBLE qui délivre le stimulus demandé,
sous les contraintes de sécurité.
Dose-reponse detectee chez cet athlete : competence +0.339 contre « moyenne »,
IC 95 % [+0.055 · +0.524], 38 plis.
```

*(The CLI speaks French: "this plan looks for the LOWEST load that delivers the
requested stimulus… dose-response detected for this athlete: skill +0.339 vs.
mean.")* A new athlete gets a **maturity ladder** instead: which capabilities
are available today, how many days the others need, and what the cohort says
in the meantime.

---

## Architecture

```
raw sessions ─▶ Layer A: Signal ─▶ Layer B: Twin ─▶ Layer C: Planner ─▶ weekly plan
                cleaning, TRIMP,    load curves,     dose-response
                performance         Bayesian &       verdict, safety
                envelope            hierarchical     bounds, CP-SAT
                                    models
                         └──────── Evaluation ────────┘
               baselines · time-ordered CV · paired bootstrap ·
               detectability floors · cohort replication
```

Details, modules and data flow: [docs/architecture.md](docs/architecture.md).

---

## Quick start

```bash
pip install -e ".[dev]"

python -m src.cli ingest          # sessions → load, performance, provenance
python -m src.cli calibrate       # max/resting HR estimated, never assumed
python -m src.cli evaluate        # 5 validation protocols + detectability floors
python -m src.cli cohort          # replication on 61 athletes
python -m src.cli controles       # placebos: does the headline survive? (--cohorte: ~20 min)
python -m src.cli plan            # next week, and what it does not promise
python -m src.cli validate-plan   # the planner's safety bounds against real data
python -m src.cli responders      # who responds, tested out of sample
python -m src.cli pool            # hierarchical Bayesian model (~2 h 30)

streamlit run app/main_dashboard.py
pytest                            # 400+ tests, offline by default
```

Optional foundation models (Chronos-2, TTM):
`pip install -e ".[tsfm]"` then `python -m src.cli evaluate --models chronos2,ttm`.

---

## Engineering highlights

- **Bayesian modelling with PyMC.** The posterior revealed what a point fit
  would have hidden: fitness and fatigue gains correlated at 0.986, the
  single-athlete model is not identified. Reparametrising on the net effect cut
  sampling from **22 hours to 26 minutes**.
- **Hierarchical pooling across 62 athletes** to identify the time constants
  and the between-athlete dispersion — then a control experiment showing about
  a quarter of those constants is an artefact of the smoothing window.
- **Constraint optimisation with OR-Tools CP-SAT.** Training rules are
  combinatorial (hard/easy spacing, repetition bounds, load ramps), not
  continuous.
- **Foundation models as a non-parametric referee.** Chronos-2 (120 M
  parameters) given past and future load tests whether load carries
  information without assuming a functional form. A test also showed that
  TTM's advertised covariate support is inert in zero-shot — bit-for-bit.
- **Provenance enforced in code.** Every session carries an explicit data
  source; synthetic data requires an explicit flag; a fixture checks that no
  test writes to `data/`. No physiological constant is hard-coded.
- **Validated against an external implementation.** Our TRIMP against
  GoldenCheetah's on 863 sessions: r = 0.982, slope 0.934.

Stack: `pandas` · `numpy` · `scipy` · `PyMC` / `ArviZ` · `OR-Tools` ·
`Streamlit` · `Plotly` · `pytest` · `ruff` — optional `torch` ·
`chronos-forecasting` · `granite-tsfm`.

---

## What's missing to go further

The method is in place and has produced a replicated result. What limits the
next step is data, and each gap is known and quantified:

| missing | what it would unlock |
|---|---|
| **Session types** (intervals, tempo, endurance) — absent from public summaries | validating the planner's per-type ceilings, the half of it not yet measured |
| **More athletes** (beyond 61) | predicting *who* responds from training history — the current test misses its detectability floor at 0.40 σ |
| **Declared maximal efforts** (tests, races) | a performance target that measures capacity, not the ride |
| **HRV, sleep, perceived exertion** | a measured fatigue state; the HRV safety rule is wired but has no input |
| **Running data across several athletes** | a cohort result for the second discipline, today based on one athlete |
| **Planned (not realised) future load** | an honest score for the planner in real use. Replacing it by the recent average costs little on the reference athlete (+0.328 instead of +0.339) and leaves 18 detections out of 58 |

What is already settled: nothing known about an athlete **on day one** predicts
whether they will respond (well-powered null, floor 0.05 σ) — which is why the
system measures the response per athlete rather than guessing it.

---

## Lessons learned

- **The estimand matters more than the model.** Changing the question asked of
  the data did more than any change of algorithm.
- **Fitting is not predicting.** The hierarchical model finds a load effect in
  61 of 62 athletes in sample; out of sample, 23 of 61. Every fit here is
  published with its out-of-sample counterpart.
- **A gap without an interval is worth nothing.** Chronos-2 ranks first by
  0.003 R²; the paired bootstrap says [−0.172 · +0.255].
- **"Found nothing" is not "nothing there".** Two conclusions flipped as the
  cohort grew from 13 to 61 athletes; a detectability floor says in advance
  how many subjects a question needs.
- **A clean p-value can be an artefact.** A naive protocol said a safety rule
  cost 0.333 σ at p < 0.0001. Three confounders later, the effect was −0.042,
  p = 0.18.
- **Attack your own headline.** The placebos confirmed one published claim and
  removed another: "load hurts 5 athletes" is what chance gives.

---

## Documentation

| | |
|---|---|
| [**Results**](docs/results.md) | full log of measurements, every table |
| [**Method**](docs/method.md) | protocols, what is real, what is missing, safeguards |
| [**Architecture**](docs/architecture.md) | modules, data flow, getting started |
| [**AGENTS.md**](AGENTS.md) | the repository's non-negotiable rules |

Data: [GoldenCheetah OpenData](https://osf.io/6hfpz/) — public, anonymised, no
GPS coordinates. License: [MIT](LICENSE).
