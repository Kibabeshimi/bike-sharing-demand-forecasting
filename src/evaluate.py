"""Chronological holdout and expanding-window evaluation helpers."""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return mean absolute and root mean squared errors."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {"MAE": float(np.mean(np.abs(y_true - y_pred))),
            "RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))}


def chronological_holdout(frame: pd.DataFrame, test_days: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the final test_days observations from an ordered frame."""
    if test_days < 1 or test_days >= len(frame):
        raise ValueError("test_days must be between 1 and len(frame)-1")
    ordered = frame.sort_values("dteday", kind="stable").reset_index(drop=True)
    return ordered.iloc[:-test_days].copy(), ordered.iloc[-test_days:].copy()


def expanding_cv(frame: pd.DataFrame, predictor, feature_columns: list[str], target: str = "cnt",
                 n_splits: int = 5) -> dict[str, float]:
    """Evaluate a predictor over expanding chronological validation folds."""
    ordered = frame.sort_values("dteday", kind="stable").reset_index(drop=True)
    splitter = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics = []
    for train_idx, test_idx in splitter.split(ordered):
        model = predictor()
        model.fit(ordered.iloc[train_idx][feature_columns], ordered.iloc[train_idx][target])
        pred = model.predict(ordered.iloc[test_idx][feature_columns])
        fold_metrics.append(regression_metrics(ordered.iloc[test_idx][target], pred))
    return {"MAE": float(np.mean([m["MAE"] for m in fold_metrics])),
            "RMSE": float(np.mean([m["RMSE"] for m in fold_metrics])), "folds": n_splits}
