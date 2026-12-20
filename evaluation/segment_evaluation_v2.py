
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURES_PATH = Path("data/processed/hourly_features_v2.parquet")
DB_PATH = Path("data/warehouse/fleetsense.duckdb")
OUTPUT_PATH = Path("evaluation/segment_evaluation_v2.csv")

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

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "WAPE_percent": (
            np.sum(absolute_errors) / total_actual * 100
            if total_actual > 0
            else np.nan
        ),
    }


def get_hour_band(hour):
    if 0 <= hour <= 5:
        return "Night"
    if 6 <= hour <= 11:
        return "Morning"
    if 12 <= hour <= 17:
        return "Afternoon"
    return "Evening"


def main():
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(FEATURES_PATH)

    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Inspect it before replacing."
        )

    print("Reading V2 features...")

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
    """, params=[str(FEATURES_PATH)]).df()

    print("Reading borough information...")

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        zones = con.execute("""
            SELECT zone_id, borough
            FROM dim_zones
        """).df()
    finally:
        con.close()

    df = df.merge(
        zones,
        left_on="pickup_zone",
        right_on="zone_id",
        how="left",
    )

    df["borough"] = df["borough"].fillna("Unknown")
    df["pickup_date"] = pd.to_datetime(df["pickup_date"])
    df["hour_band"] = df["hour"].apply(get_hour_band)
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
            raise ValueError(f"Empty data in {fold}")

        if len(train_df) > TRAIN_SAMPLE_SIZE:
            train_df = train_df.sample(
                n=TRAIN_SAMPLE_SIZE,
                random_state=RANDOM_STATE,
            )

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df["residual_target"]
        X_test = test_df[FEATURE_COLUMNS]

        actual = test_df["trip_count"].to_numpy(dtype=float)
        baseline = test_df["lag_168h"].to_numpy(dtype=float)

        models = {
            "SeasonalNaive": None,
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

        print(f"\nEvaluating {fold}...")

        for model_name, model in models.items():
            if model is None:
                predictions = baseline
            else:
                print(f"Training {model_name}...")
                model.fit(X_train, y_train)

                adjustment = model.predict(X_test)
                predictions = np.maximum(baseline + adjustment, 0)

            evaluation_df = test_df[
                ["borough", "hour_band"]
            ].copy()

            evaluation_df["actual"] = actual
            evaluation_df["predicted"] = predictions

            for segment_type, segment_column in [
                ("Borough", "borough"),
                ("HourBand", "hour_band"),
            ]:
                for segment, group in evaluation_df.groupby(
                    segment_column,
                    dropna=False,
                ):
                    metrics = calculate_metrics(
                        group["actual"].to_numpy(),
                        group["predicted"].to_numpy(),
                    )

                    results.append({
                        "fold": fold,
                        "model": model_name,
                        "segment_type": segment_type,
                        "segment": segment,
                        "records": len(group),
                        **metrics,
                    })

            print(f"{model_name} evaluation completed.")

    results_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nSegment evaluation completed!")
    print(f"Saved to: {OUTPUT_PATH}")
    print(f"Total evaluation rows: {len(results_df):,}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
