from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURES_PATH = Path("data/processed/hourly_features_v2.parquet")
OUTPUT_PATH = Path("evaluation/statsmodels_ols_comparison.csv")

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

SAMPLE_SIZE = 100_000
RANDOM_STATE = 42

FOLDS = [
    ("fold_1", "2025-12-01", "2025-12-07"),
    ("fold_2", "2025-12-08", "2025-12-14"),
    ("fold_3", "2025-12-15", "2025-12-21"),
]


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    denominator = np.sum(np.abs(actual))
    wape = (
        np.sum(np.abs(actual - predicted)) / denominator * 100
        if denominator > 0
        else np.nan
    )

    return mae, rmse, wape


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Refusing to overwrite it."
        )

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(FEATURES_PATH)

    print("Loading feature data...")

    required_columns = ["pickup_date", "trip_count"] + FEATURE_COLUMNS
    df = pd.read_parquet(FEATURES_PATH, columns=required_columns)
    df["pickup_date"] = pd.to_datetime(df["pickup_date"])

    results = []

    for fold_name, start_date, end_date in FOLDS:
        print(f"\nProcessing {fold_name}...")

        train_df = df[
            (df["pickup_date"] < start_date)
            & df["lag_504h"].notna()
        ].copy()

        test_df = df[
            (df["pickup_date"] >= start_date)
            & (df["pickup_date"] <= end_date)
            & df["lag_504h"].notna()
        ].copy()

        if len(train_df) > SAMPLE_SIZE:
            train_df = train_df.sample(
                n=SAMPLE_SIZE,
                random_state=RANDOM_STATE,
            )

        train_df = train_df.dropna(
            subset=FEATURE_COLUMNS + ["trip_count", "lag_168h"]
        )
        test_df = test_df.dropna(
            subset=FEATURE_COLUMNS + ["trip_count", "lag_168h"]
        )

        X_train = train_df[FEATURE_COLUMNS].astype(float)
        X_test = test_df[FEATURE_COLUMNS].astype(float)

        y_train = (
            train_df["trip_count"].astype(float)
            - train_df["lag_168h"].astype(float)
        )
        y_test = test_df["trip_count"].astype(float)

        baseline = test_df["lag_168h"].astype(float).to_numpy()

        X_train_const = sm.add_constant(
            X_train, has_constant="add"
        )
        X_test_const = sm.add_constant(
            X_test, has_constant="add"
        )

        model = sm.OLS(y_train, X_train_const).fit()

        residual_predictions = model.predict(X_test_const)
        predictions = np.maximum(
            0,
            baseline + np.asarray(residual_predictions),
        )

        mae, rmse, wape = calculate_metrics(y_test, predictions)
        _, _, baseline_wape = calculate_metrics(y_test, baseline)

        results.append({
            "fold": fold_name,
            "model": "Statsmodels_OLS",
            "train_records": len(train_df),
            "test_records": len(test_df),
            "mae": mae,
            "rmse": rmse,
            "wape_pct": wape,
            "seasonal_naive_wape_pct": baseline_wape,
            "r_squared": model.rsquared,
        })

        print(f"Training records: {len(train_df):,}")
        print(f"Testing records: {len(test_df):,}")
        print(f"OLS WAPE: {wape:.2f}%")
        print(f"Seasonal naive WAPE: {baseline_wape:.2f}%")

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nComparison completed.")
    print(results_df.to_string(index=False))
    print(
        "\nAverage OLS WAPE: "
        f"{results_df['wape_pct'].mean():.2f}%"
    )
    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
