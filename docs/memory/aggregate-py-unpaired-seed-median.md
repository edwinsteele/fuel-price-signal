---
name: aggregate-py-unpaired-seed-median
description: aggregate.py takes a difference of medians over paired seeds; deliberately not fixed — compute the paired version yourself if you read per-fold signs.
metadata:
  type: project
---

`experiments/lib/aggregate.py`'s `delta_<cohort>_median` is
`median_over_seeds(candidate_ll) - median_over_seeds(R0_ll)`. The seeds are paired, so
the median of the paired per-seed differences is the better estimator, and the two can
disagree on a fold's **sign** (batch1 `tgp_cycle_displacement`: up to 0.0127 nats apart,
fold 2 flips from +0.0036 paired to -0.0090 published).

**Don't fix it in passing.** `fps-2kc` was closed as not worth doing: the per-fold
screen delta barely predicts the arbiter, and a change would move the published
per-fold columns of every candidate already graded.

If you are about to read per-fold screen signs, compute the paired version yourself:
`per_fold_delta_ll(paired=True)` in
`experiments/2026-08-31_tau_distance_of_logloss_gain/run.py`, whose README § "Incidental
finding" has both conventions side by side.
