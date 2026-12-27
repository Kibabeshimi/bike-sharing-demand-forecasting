"""Leakage-aware feature construction for daily bike demand."""

from pathlib import Path
import math

import pandas as pd

TARGET = "cnt"
FORBIDDEN_TARGET_FEATURES = {"casual", "registered"}
WEATHER_COLUMNS = ["weathersit", "temp", "hum", "windspeed"]


def load_daily_data(path: str | Path = "data/day.csv") -> pd.DataFrame:
    """Load daily records, validate required fields, and sort by date."""
    df = pd.read_csv(path, parse_dates=["dteday"])
    required = {"dteday", TARGET}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df.sort_values("dteday", kind="stable").reset_index(drop=True)
    if df["dteday"].duplicated().any():
        raise ValueError("Daily dates must be unique")
    if df.isna().any().any():
        raise ValueError("Input data contains missing values")
    return df


def build_features(df: pd.DataFrame, include_weather: bool = False) -> pd.DataFrame:
    """Build calendar and strictly past-only demand features."""
    if "dteday" not in df or TARGET not in df:
        raise ValueError("Input must contain dteday and cnt")
    out = df.copy().sort_values("dteday", kind="stable").reset_index(drop=True)
    dates = pd.to_datetime(out["dteday"])
    out["day_of_year"] = dates.dt.dayofyear
    out["day_sin"] = (2 * math.pi * dates.dt.dayofyear / 365.25).map(math.sin)
    out["day_cos"] = (2 * math.pi * dates.dt.dayofyear / 365.25).map(math.cos)
    out["cnt_lag_1"] = out[TARGET].shift(1)
    out["cnt_lag_7"] = out[TARGET].shift(7)
    out["cnt_roll_mean_7"] = out[TARGET].shift(1).rolling(7, min_periods=7).mean()
    out["cnt_roll_mean_28"] = out[TARGET].shift(1).rolling(28, min_periods=28).mean()
    features = ["season", "yr", "mnth", "holiday", "weekday", "workingday", "day_of_year", "day_sin", "day_cos",
                "cnt_lag_1", "cnt_lag_7", "cnt_roll_mean_7", "cnt_roll_mean_28"]
    if include_weather:
        features += [c for c in WEATHER_COLUMNS if c in out.columns]
    assert_no_target_leakage(features)
    out = out.dropna(subset=["cnt_lag_1", "cnt_lag_7", "cnt_roll_mean_7", "cnt_roll_mean_28"]).copy()
    out.attrs["feature_columns"] = features
    return out


def assert_no_target_leakage(feature_columns: list[str]) -> None:
    """Reject segment totals and the contemporaneous target as predictors."""
    leaked = FORBIDDEN_TARGET_FEATURES.intersection(feature_columns)
    if TARGET in feature_columns:
        leaked.add(TARGET)
    if leaked:
        raise ValueError(f"Target leakage in feature columns: {sorted(leaked)}")

