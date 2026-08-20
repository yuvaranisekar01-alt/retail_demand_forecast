"""
Feature engineering functions for the retail demand forecasting project.
All lag/rolling features are leakage-safe: they only ever use past values
relative to the row being computed.
"""

import pandas as pd


def add_calendar_features(df):
    """Add day-of-week, month, year, and weekend indicator features."""
    df = df.copy()
    df['day_of_week'] = df['date'].dt.dayofweek       # 0=Monday, 6=Sunday
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['day_of_year'] = df['date'].dt.dayofyear
    df['week_of_year'] = df['date'].dt.isocalendar().week
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    return df


def add_lag_features(df, lags=[1, 7, 14, 30]):
    """Add lagged sales features, grouped per store-item series."""
    df = df.copy()
    df = df.sort_values(['store', 'item', 'date'])
    for lag in lags:
        df[f'lag_{lag}'] = df.groupby(['store', 'item'])['sales'].shift(lag)
    return df


def add_rolling_features(df, windows=[7, 30]):
    """Add rolling mean/std features. Shifted by 1 day first to avoid leakage
    (the current day's own sales value is never included in its own rolling window)."""
    df = df.copy()
    for w in windows:
        df[f'rolling_mean_{w}'] = df.groupby(['store', 'item'])['sales'].transform(
            lambda x: x.shift(1).rolling(w).mean()
        )
    df['rolling_std_7'] = df.groupby(['store', 'item'])['sales'].transform(
        lambda x: x.shift(1).rolling(7).std()
    )
    return df


def build_features(df):
    """Run the full feature engineering pipeline in one call."""
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    return df


