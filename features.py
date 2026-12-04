"""features.py -- Shared feature-building utilities for Part B and Part D (copilot.py)."""
import numpy as np
import pandas as pd

SNAP_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_table(subs_df: pd.DataFrame, rech_df: pd.DataFrame) -> pd.DataFrame:
    """Join point-in-time recharge aggregates as of 2026-03-31 onto subscriber rows."""
    subs = subs_df.copy()
    # Convert Python None (e.g. from SQLite single-row reads) to np.nan so encoders/imputers see true missing values
    subs = subs.where(subs.notna(), np.nan)

    rech = rech_df.copy()
    if len(rech) > 0:
        rech["recharge_date_dt"] = pd.to_datetime(rech["recharge_date"], format="%Y-%m-%d")
        rech = rech[rech["recharge_date_dt"] <= SNAP_DATE].copy()

        success_mask = rech["status"] == "success"
        failed_mask = rech["status"] == "failed"

        succ_counts = (
            rech.loc[success_mask]
            .groupby("subscriber_id")["recharge_id"]
            .count()
            .rename("n_success_6m")
        )
        fail_counts = (
            rech.loc[failed_mask]
            .groupby("subscriber_id")["recharge_id"]
            .count()
            .rename("n_failed_6m")
        )
        last_succ = (
            rech.loc[success_mask]
            .groupby("subscriber_id")["recharge_date_dt"]
            .max()
            .rename("last_success_date")
        )

        agg = pd.concat([succ_counts, fail_counts, last_succ], axis=1).reset_index()
        agg["recency_days"] = (SNAP_DATE - agg["last_success_date"]).dt.days.astype(float)
        agg = agg.drop(columns=["last_success_date"])
    else:
        agg = pd.DataFrame(columns=["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"])

    merged = subs.merge(agg, on="subscriber_id", how="left")
    merged["n_success_6m"] = merged["n_success_6m"].fillna(0).astype(int)
    merged["n_failed_6m"] = merged["n_failed_6m"].fillna(0).astype(int)
    merged["recency_days"] = pd.to_numeric(merged["recency_days"], errors="coerce").astype(float)

    for col in NUMERIC_FEATURES:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").astype(float)

    return merged
