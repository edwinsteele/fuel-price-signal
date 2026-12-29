from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_with_deltas(
    df_rows: pd.DataFrame,
    cohort_ll_map: dict[str, str],
    baseline_run: str = "R0",
) -> pd.DataFrame:
    """Group by (fold, regime, run); compute mean/median/seedstd per cohort.

    Appends delta_* columns (vs baseline_run) for both mean and median
    aggregations. The _mean_base and _median_base reference columns are kept
    in the returned DataFrame so they end up in fold_run.csv.
    """
    agg_kwargs: dict[str, tuple[str, object]] = {}
    for col in cohort_ll_map.values():
        agg_kwargs[f"{col}_mean"] = (col, "mean")
        agg_kwargs[f"{col}_median"] = (col, "median")
        agg_kwargs[f"{col}_seedstd"] = (col, lambda s: float(np.nanstd(s, ddof=1)))
    fold_run = df_rows.groupby(["fold", "regime", "run"], as_index=False).agg(**agg_kwargs)

    base_rename = {}
    for c in cohort_ll_map.values():
        base_rename[f"{c}_mean"] = f"{c}_mean_base"
        base_rename[f"{c}_median"] = f"{c}_median_base"
    missing_folds = set(fold_run["fold"].unique()) - set(
        fold_run.loc[fold_run["run"] == baseline_run, "fold"]
    )
    if missing_folds:
        raise ValueError(
            f"baseline_run {baseline_run!r} has no rows for folds {sorted(missing_folds)}; "
            "check that the baseline run completed for all folds."
        )

    base = fold_run[fold_run["run"] == baseline_run][
        ["fold"]
        + [f"{c}_mean" for c in cohort_ll_map.values()]
        + [f"{c}_median" for c in cohort_ll_map.values()]
    ].rename(columns=base_rename)
    fold_run = fold_run.merge(base, on="fold")
    for c in cohort_ll_map.values():
        fold_run[f"delta_{c}_mean"] = fold_run[f"{c}_mean"] - fold_run[f"{c}_mean_base"]
        # A difference of medians over *paired* seeds, not the median of the paired
        # per-seed differences, so it can disagree with the paired value on a fold's
        # sign (batch1 tgp_cycle_displacement fold 2: +0.0036 paired, -0.0090 here).
        # Deliberately unfixed (fps-2kc): the per-fold screen delta barely predicts the
        # arbiter, and changing it would move every graded candidate's published
        # columns. To read per-fold signs, use `per_fold_delta_ll(paired=True)` in
        # experiments/2026-08-31_tau_distance_of_logloss_gain/run.py.
        fold_run[f"delta_{c}_median"] = fold_run[f"{c}_median"] - fold_run[f"{c}_median_base"]

    return fold_run
