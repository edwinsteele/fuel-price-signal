---
name: five-all-nan-lga-trough-columns
description: Five locked LGA trough columns are permanently 100% NaN, so a complete-case mask over the locked set selects zero rows.
metadata:
  type: project
---

`days_since_trough_entry_{bayside,botany_bay,hunters_hill,lane_cove,waverley}` are in
`LOCKED_FEATURE_COLUMNS` but entirely NaN in the real features frame, because those LGAs
never produced a confirmed trough. This is permanent, not a data bug.

Anything that fits, regresses or correlates across the whole locked set with a
complete-case mask (`dropna()`, `notna().all(axis=1)`) selects **zero rows** and reports
NaN with no error. Drop them first, as `usable_predictors()` in
`experiments/pipeline/redundancy.py` does, and count 49 usable columns, not 54.

Synthetic test frames don't reproduce this. Smoke-run against `data/features.parquet`.
