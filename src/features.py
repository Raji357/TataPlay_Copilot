
import pandas as pd


CUTOFF_DATE = pd.Timestamp("2026-03-31")


def build_features(subscribers, recharges, cutoff_date=CUTOFF_DATE):
    """
    Build the same subscriber features used by the churn model.
    """

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    # Consider recharge records up to the cutoff date
    recharges = recharges[
        recharges["recharge_date"] <= cutoff_date
    ].copy()

    # Separate successful and failed recharges
    successful = recharges[
        recharges["status"].str.lower() == "success"
    ]

    failed = recharges[
        recharges["status"].str.lower() == "failed"
    ]

    # Count recharge records
    success_counts = (
        successful.groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_counts = (
        failed.groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Last successful recharge date
    last_success = (
        successful.groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )

    # Merge features with subscriber data
    model_data = subscribers.merge(
        success_counts,
        on="subscriber_id",
        how="left"
    )

    model_data = model_data.merge(
        failed_counts,
        on="subscriber_id",
        how="left"
    )

    model_data = model_data.merge(
        last_success,
        on="subscriber_id",
        how="left"
    )

    # Missing recharge counts become zero
    model_data["n_success_6m"] = (
        model_data["n_success_6m"].fillna(0).astype(int)
    )

    model_data["n_failed_6m"] = (
        model_data["n_failed_6m"].fillna(0).astype(int)
    )

    # Calculate days since last successful recharge
    model_data["recency_days"] = (
        cutoff_date - model_data["last_success_date"]
    ).dt.days

    return model_data
