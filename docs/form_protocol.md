# A twin that reads every ride: protocol, frozen before the scores

Part 1 was committed before the prototype had produced a single score, part 2
before its placebos and alerts were run (see the git history of this file).
Results, whichever way they went: [results.md](results.md), section "Form read
from every ride".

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

# Part 2: what part 1 left open, frozen before running it

Part 1 was scored and its adoption rule was met. Two gaps remain before the
result can carry the project.

## Placebo

Could these gains appear when form never moves? Shuffle whole rides (power,
heart rate and duration together) between the dates of the same athlete. The
relation between heart rate and power is kept, the order of time is destroyed.
Same models, same folds, parameters refitted. 20 cohorts of placebos.

Expected before running: `static+last` copies the noise of one ride, so it
should lose to `twin` by about 0.5 **even in a placebo**. If so, "beats the last
value on 61 athletes out of 61" is arithmetic and is withdrawn as evidence. The
comparison that carries the claim is then `twin` against `static`.

**Rule.** The claim "form moves, and the twin follows it" stands if the measured
count of athletes with a positive gain over `static`, and the count with an
interval above zero, both exceed every one of the 20 placebo cohorts.

## Alert

One ride says little. The filter can state a change of LEVEL: the level today
minus the level 28 days ago, with the variance of that difference (the past
level is carried in the state, so the covariance is exact within the model).

- **Decision days:** the origin of each 28-day fold, so decisions do not overlap.
- **Alert:** the model gives at least 95 % to a drop (or to a rise).
- **Confirmed:** over the next 28 days, the mean power for heart rate and
  duration is on the announced side of the level of 28 days ago. The alert is
  judged only on rides it has not seen. At least 3 rides in each window.
- **Base rate:** the same event over ALL judged decision days, alert or not.

**Rule.** Alerts ship if, over the cohort, there are at least 30 of a kind and
the lower bound of the confirmation rate (95 %, bootstrap over athletes) exceeds
the base rate. Otherwise the level is shown without an alert. Drop and rise are
judged separately. One pass, no tuning of the 95 %, the 28 days or the 3 rides.
