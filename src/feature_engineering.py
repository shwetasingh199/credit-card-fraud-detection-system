import pandas as pd
import numpy as np


def create_velocity_features(df):
    df = df.sort_values(by="TransactionDate")

    # Time difference between transactions
    df["time_diff"] = df["TransactionDate"].diff().dt.total_seconds().fillna(0)

    # Transactions per "window" (approx)
    df["tx_count_rolling"] = (
        df["TransactionID"].rolling(window=5, min_periods=1).count()
    )

    # Amount rolling mean
    df["amount_rolling_mean"] = (
        df["Amount"].rolling(window=5, min_periods=1).mean()
    )

    return df


def create_ratio_features(df):
    # Avoid division by zero
    df["amount_to_mean_ratio"] = df["Amount"] / (
        df["amount_rolling_mean"] + 1e-6
    )

    df["amount_zscore"] = (
        df["Amount"] - df["amount_rolling_mean"]
    ) / (df["amount_rolling_mean"] + 1e-6)

    return df


def engineer_features(df):
    df = create_velocity_features(df)
    df = create_ratio_features(df)

    return df