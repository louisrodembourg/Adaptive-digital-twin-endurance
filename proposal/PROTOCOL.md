# Proposal: a twin that reads every ride — protocol, frozen before any score

Status: **proposal, not adopted**. This file is committed before the prototype
has produced a single score; results go to `proposal/RESULTS.md`.

## The barrier

The published target is the 42-day rolling maximum of 20-minute power. It is
autocorrelated by construction (persistence is near-unbeatable), it only moves
when the athlete happens to go hard, and it rises mechanically when they ride
more often (`cli controles`). Hard to beat, slow, and confounded.

## The question a coach asks

"He rode 231 W at 148 bpm yesterday. Is that normal, progress, or a warning?"

## Alternatives considered

1. **Predict the change of the envelope over 28 days.** Removes persistence's
   free score, keeps the rare maxima and the ride-count artefact. Rejected.
2. **Model the whole power-duration curve.** Richer description, but every
   point of the curve is still a maximum of whatever efforts were made. Rejected.
3. **Off-the-shelf forecaster on the envelope.** Already done here
   (Chronos-2, TTM): ties with persistence. Rejected.
4. **Latent form read from every ride — chosen.** Power for a given heart rate
   and duration is available for each ride, maximal or not.

## Data

Rides `Bike` / `VirtualRide`, at least 20 min, mean HR in [90, 200] bpm,
normalised power (NP) in [50, 600] W. In GoldenCheetah summaries: `coggan_np`,
`average_hr`, `workout_time`. An athlete without them is listed as dropped.

- Target of a ride: `y = 100 * ln(NP)`; an error of 1 reads as about 1 % of power.
- Known when judging the ride: its mean HR and duration, and all EARLIER rides.
- Load: `trimp_bike`, 42/12-day averages as published, read the day BEFORE the ride.

## Models

One Kalman filter; variants differ by one ingredient.

| name | what it is |
|---|---|
| `twin` | level = random walk (variance q per day) + b1·HR + b2·ln(duration) + noise r |
| `static` | the same with q = 0: form never moves |
| `twin+load` | `twin` + k1·fitness + k2·fatigue |
| `static+load` | `static` + k1·fitness + k2·fatigue |
| `static+last` | `static` + last residual: persistence with the same information |
| `static+ewma` | `static` + moving average of residuals (half-life 5 rides, the repo's) |
| `last`, `ewma`, `mean` | the repo's baselines on y, blind to HR and duration |

q and r: maximum likelihood on rides before each fold's origin only.

## Evaluation

Time-ordered 28-day calendar folds after 180 days (`horizon_splits`), at least
8 folds. Score: the repo's paired block bootstrap over folds
(`paired_block_bootstrap`, skill = reduction of squared error).

- **online** (primary): the filter updates after each ride, predicts the next.
- **28-day** (secondary): nothing is updated after the fold's origin.
- Coverage of the 90 % interval, Gaussian and rescaled by the 90th percentile
  of past standardised errors (known before each fold).

**Primary comparisons, online:** `twin` vs `static`, and `twin` vs
`static+last`. **Load:** `twin+load` vs `twin`, `static+load` vs `static`.
Everything else is descriptive. All variants are reported, both horizons.

**Decision on the cohort** (same rule as `cli cohort`: `screen_cache`, default
`CohortCriteria`): adopt if both primary comparisons have a positive median
gain and a two-sided sign test below 0.025. A negative outcome is published too.

Scores here are on a different target from the published ones. They are never
compared with +0.339 or with the envelope's R².

## Amendment, after a crash and before any cohort score

The first cohort run stopped on its second athlete, whose first fold had ten
earlier rides or fewer: nothing to fit. No score had been printed or saved.
Folds with fewer than 30 earlier rides are now skipped, for every variant
alike. Nothing changes for the reference athlete (70 rides before the first fold).
