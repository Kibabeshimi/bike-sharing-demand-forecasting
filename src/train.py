"""Run leakage-aware daily bike demand baselines and model comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .evaluate import chronological_holdout, expanding_cv, regression_metrics
    from .features import build_features, load_daily_data
except ImportError:
    from evaluate import chronological_holdout, expanding_cv, regression_metrics
    from features import build_features, load_daily_data


def ridge_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def hgb_model():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42)


def run(data_path: str, reports_dir: str, test_days: int = 90, cv_splits: int = 5) -> dict:
    df = load_daily_data(data_path)
    no_weather = build_features(df, include_weather=False)
    weather = build_features(df, include_weather=True)
    feature_cols = no_weather.attrs["feature_columns"]
    weather_cols = weather.attrs["feature_columns"]
    train, test = chronological_holdout(no_weather, test_days)
    weather_train, weather_test = chronological_holdout(weather, test_days)
    truth = test["cnt"].to_numpy()
    predictions: dict[str, np.ndarray] = {
        "naive_lag_1": test["cnt_lag_1"].to_numpy(),
        "naive_lag_7": test["cnt_lag_7"].to_numpy(),
        "rolling_mean_7": test["cnt_roll_mean_7"].to_numpy(),
    }
    fitted = {}
    for name, factory, tr, te, cols in [
        ("ridge", ridge_model, train, test, feature_cols),
        ("hgb", hgb_model, train, test, feature_cols),
        ("ridge (+ weather)", ridge_model, weather_train, weather_test, weather_cols),
    ]:
        model = factory()
        model.fit(tr[cols], tr["cnt"])
        predictions[name] = model.predict(te[cols])
        fitted[name] = (model, cols)

    # Forecast both user segments with the same target-safe history features, then sum.
    seg_models = []
    for segment in ("casual", "registered"):
        model = ridge_model()
        model.fit(train[feature_cols], df.set_index("dteday").reindex(train["dteday"])[segment].to_numpy())
        seg_models.append(model.predict(test[feature_cols]))
    predictions["segment_ridge_sum"] = seg_models[0] + seg_models[1]

    results = {}
    for name, pred in predictions.items():
        results[name] = {"holdout": regression_metrics(truth, pred)}
    for name, factory, cols, frame in [
        ("ridge", ridge_model, feature_cols, no_weather),
        ("hgb", hgb_model, feature_cols, no_weather),
        ("ridge (+ weather)", ridge_model, weather_cols, weather),
    ]:
        results[name]["cv"] = expanding_cv(frame.iloc[:-test_days], factory, cols, n_splits=cv_splits)

    out = Path(reports_dir)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    save_overview(df, figs)
    save_predictions(test, truth, predictions["ridge"], figs)
    save_ablation(results, figs)
    payload = {"dataset": {"rows": len(df), "date_start": str(df.dteday.min().date()), "date_end": str(df.dteday.max().date()),
                            "missing_values": int(df.isna().sum().sum()), "holdout_days": test_days,
                            "holdout_start": str(test.dteday.min().date()), "cv_splits": cv_splits,
                            "evaluation": "rolling one-day-ahead; lag features use previously observed demand"},
               "models": results,
               "weather_note": "ridge (+ weather) uses same-day weather observations and is not forecast-safe unless those weather values are available at prediction time."}
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame([{ "model": name, **values["holdout"],
                    "CV_MAE": values.get("cv", {}).get("MAE"), "CV_RMSE": values.get("cv", {}).get("RMSE")}
                   for name, values in results.items()]).to_csv(out / "metrics.csv", index=False)
    return payload


def save_overview(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(df.dteday, df.cnt, linewidth=1)
    ax.set(title="Daily Bike Sharing Demand", xlabel="Date", ylabel="Daily Rentals")
    ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(path / "demand_overview.png", dpi=160); plt.close(fig)
    by_day = df.groupby("weekday")[["casual", "registered"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(by_day.index, by_day.registered, marker="o", label="Registered")
    ax.plot(by_day.index, by_day.casual, marker="o", label="Casual")
    ax.set(title="Average Rentals by Weekday and User Segment", xlabel="Weekday (0=Sunday)", ylabel="Average Rentals")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(path / "weekday_segments.png", dpi=160); plt.close(fig)


def save_predictions(test: pd.DataFrame, truth: np.ndarray, pred: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(test.dteday, truth, label="Actual", linewidth=1.2)
    ax.plot(test.dteday, pred, label="Ridge", linewidth=1.2)
    ax.set(title="90-Day Holdout: Ridge vs Actual", xlabel="Date", ylabel="Daily Rentals")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(path / "holdout_ridge_vs_actual.png", dpi=160); plt.close(fig)


def save_ablation(results: dict, path: Path) -> None:
    names = ["ridge", "ridge (+ weather)", "hgb"]
    vals = [results[n]["holdout"]["MAE"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, vals, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set(title="Holdout MAE by Feature Set", ylabel="MAE (rentals)")
    ax.grid(axis="y", alpha=0.25); fig.tight_layout(); fig.savefig(path / "error_ablation.png", dpi=160); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/day.csv")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--test-days", type=int, default=90)
    parser.add_argument("--cv-splits", type=int, default=5)
    args = parser.parse_args()
    payload = run(args.data, args.reports, args.test_days, args.cv_splits)
    for name, metrics in payload["models"].items():
        print(f"{name}: holdout MAE={metrics['holdout']['MAE']:.1f}, RMSE={metrics['holdout']['RMSE']:.1f}" +
              (f"; CV MAE={metrics['cv']['MAE']:.1f}, RMSE={metrics['cv']['RMSE']:.1f}" if "cv" in metrics else ""))


if __name__ == "__main__":
    main()
