from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURES_PATH = Path("data/processed/hourly_features_v2.parquet")
OUTPUT_PATH = Path("evaluation/multi_lag_residual_comparison.csv")

FEATURE_COLUMNS = [
    "pickup_zone",
    "lag_168h",
    "lag_336h",
    "lag_504h",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "is_floating_holiday",
]

FOLDS = {
    "fold_1": ("2025-12-01", "2025-12-07"),
    "fold_2": ("2025-12-08", "2025-12-14"),
    "fold_3": ("2025-12-15", "2025-12-21"),
}

TRAIN_SAMPLE_SIZE = 100_000
RANDOM_STATE = 42


def calculate_metrics(actual, predicted):
    absolute_errors = np.abs(actual - predicted)
    total_actual = np.sum(actual)

    wape = (
        np.sum(absolute_errors) / total_actual * 100
        if total_actual > 0
        else np.nan
    )

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "WAPE_percent": wape,
    }


def main():
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(FEATURES_PATH)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Inspect it before replacing."
        )

    print("Reading V2 feature dataset...")

    df = duckdb.query("""
        SELECT
            pickup_date,
            pickup_zone,
            trip_count,
            lag_168h,
            lag_336h,
            lag_504h,
            hour,
            day_of_week,
            month,
            is_weekend,
            is_holiday,
            is_floating_holiday
        FROM read_parquet(?)
        WHERE lag_168h IS NOT NULL
          AND lag_336h IS NOT NULL
          AND lag_504h IS NOT NULL
          AND pickup_date <= DATE '2025-12-21'
        ORDER BY pickup_date, pickup_zone
    """, params=[str(FEATURES_PATH)]).df()

    df["pickup_date"] = pd.to_datetime(df["pickup_date"])

    # Learn the adjustment relative to last week's demand.
    df["residual_target"] = df["trip_count"] - df["lag_168h"]

    results = []

    for fold, (start, end) in FOLDS.items():
        start_date = pd.Timestamp(start)
        end_date = pd.Timestamp(end)

        train_df = df[df["pickup_date"] < start_date].copy()

        test_df = df[
            (df["pickup_date"] >= start_date)
            & (df["pickup_date"] <= end_date)
        ].copy()

        if train_df.empty or test_df.empty:
            raise ValueError(f"Empty train/test data in {fold}")

        if len(train_df) > TRAIN_SAMPLE_SIZE:
            train_df = train_df.sample(
                n=TRAIN_SAMPLE_SIZE,
                random_state=RANDOM_STATE,
            )

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df["residual_target"]

        X_test = test_df[FEATURE_COLUMNS]

        y_test = test_df["trip_count"].to_numpy(dtype=float)
        baseline_predictions = test_df["lag_168h"].to_numpy(dtype=float)

        print(f"\n{fold}: {start} to {end}")
        print(f"Training records: {len(train_df):,}")
        print(f"Testing records: {len(test_df):,}")

        baseline_metrics = calculate_metrics(
            y_test, baseline_predictions
        )

        results.append({
            "fold": fold,
            "model": "SeasonalNaive",
            "train_records": len(train_df),
            "test_records": len(test_df),
            **baseline_metrics,
        })

        models = {
            "RandomForestMultiLagResidual": RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "LightGBMMultiLagResidual": LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbosity=-1,
            ),
        }

        for model_name, model in models.items():
            print(f"Training {model_name}...")

            model.fit(X_train, y_train)

            predicted_adjustment = model.predict(X_test)

            predictions = np.maximum(
                baseline_predictions + predicted_adjustment,
                0,
            )

            metrics = calculate_metrics(y_test, predictions)

            results.append({
                "fold": fold,
                "model": model_name,
                "train_records": len(train_df),
                "test_records": len(test_df),
                **metrics,
            })

            print(
                f"{model_name} | "
                f"MAE: {metrics['MAE']:.3f} | "
                f"RMSE: {metrics['RMSE']:.3f} | "
                f"WAPE: {metrics['WAPE_percent']:.2f}%"
            )

    results_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nV2 multi-lag experiment completed.")
    print(f"Results saved to: {OUTPUT_PATH}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()