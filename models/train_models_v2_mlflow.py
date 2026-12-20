
from pathlib import Path

import duckdb
import mlflow
import joblib
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURES_PATH = Path("data/processed/hourly_features_v2.parquet")
OUTPUT_PATH = Path("evaluation/multi_lag_residual_comparison_mlflow.csv")

EXPERIMENT_NAME = "FleetSense_Phase2_MultiLag_Forecasting"
TRACKING_URI = "sqlite:///mlflow.db"

SAMPLE_SIZE = 100_000
RANDOM_STATE = 42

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

FOLDS = [
    ("fold_1", "2025-12-01", "2025-12-07"),
    ("fold_2", "2025-12-08", "2025-12-14"),
    ("fold_3", "2025-12-15", "2025-12-21"),
]


def calculate_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    total_actual = np.sum(np.abs(actual))
    wape = (
        np.sum(np.abs(actual - predicted)) / total_actual * 100
        if total_actual != 0
        else np.nan
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "wape": float(wape),
    }


def load_data():
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURES_PATH}"
        )

    con = duckdb.connect()
    try:
        df = con.execute(
            """
            SELECT *
            FROM read_parquet(?)
            ORDER BY pickup_date, pickup_hour, pickup_zone
            """,
            [str(FEATURES_PATH)],
        ).df()
    finally:
        con.close()

    required_columns = (
        FEATURE_COLUMNS
        + ["pickup_date", "pickup_hour", "trip_count"]
    )

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["pickup_date"] = pd.to_datetime(df["pickup_date"])

    return df


def train_and_evaluate():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Preserve the existing results; do not overwrite them."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()

    results = []

    for fold_name, start_date, end_date in FOLDS:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)

        train_df = df[
            (df["pickup_date"] < start)
            & df["lag_504h"].notna()
        ].copy()

        test_df = df[
            (df["pickup_date"] >= start)
            & (df["pickup_date"] <= end)
            & df["lag_504h"].notna()
        ].copy()

        if train_df.empty or test_df.empty:
            raise ValueError(
                f"Empty train or test data for {fold_name}"
            )

        if len(train_df) > SAMPLE_SIZE:
            train_df = train_df.sample(
                n=SAMPLE_SIZE,
                random_state=RANDOM_STATE,
            )

        X_train = train_df[FEATURE_COLUMNS]
        y_train = (
            train_df["trip_count"] - train_df["lag_168h"]
        )

        X_test = test_df[FEATURE_COLUMNS]
        y_test = test_df["trip_count"].to_numpy()

        baseline_predictions = (
            test_df["lag_168h"].to_numpy()
        )

        baseline_metrics = calculate_metrics(
            y_test,
            baseline_predictions,
        )

        with mlflow.start_run(
            run_name=f"{fold_name}_SeasonalNaive"
        ):
            mlflow.set_tags({
                "fold": fold_name,
                "model_family": "SeasonalNaive",
                "dataset": FEATURES_PATH.name,
                "forecast_horizon": "7_days",
            })

            mlflow.log_params({
                "baseline": "lag_168h",
                "fold_start": start_date,
                "fold_end": end_date,
                "training_sample_size": len(train_df),
            })

            mlflow.log_metrics(baseline_metrics)

        results.append({
            "fold": fold_name,
            "model": "SeasonalNaive",
            **baseline_metrics,
        })

        models = {
            "RandomForest": RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                random_state=RANDOM_STATE,
                verbosity=-1,
                n_jobs=-1,
            ),
        }

        for model_name, model in models.items():
            with mlflow.start_run(
                run_name=f"{fold_name}_{model_name}"
            ):
                model.fit(X_train, y_train)

                predicted_residual = model.predict(X_test)

                predictions = np.maximum(
                    0,
                    test_df["lag_168h"].to_numpy()
                    + predicted_residual,
                )

                metrics = calculate_metrics(
                    y_test,
                    predictions,
                )

                mlflow.set_tags({
                    "fold": fold_name,
                    "model_family": model_name,
                    "dataset": FEATURES_PATH.name,
                    "forecast_horizon": "7_days",
                    "target": "residual_from_lag_168h",
                })

                mlflow.log_params({
                    "fold_start": start_date,
                    "fold_end": end_date,
                    "training_sample_size": len(train_df),
                    "feature_count": len(FEATURE_COLUMNS),
                    "random_state": RANDOM_STATE,
                    "residual_target": "trip_count - lag_168h",
                })

                if model_name == "RandomForest":
                    mlflow.log_params({
                        "n_estimators": 100,
                        "max_depth": 15,
                        "min_samples_leaf": 2,
                    })
                else:
                    mlflow.log_params({
                        "n_estimators": 300,
                        "learning_rate": 0.05,
                        "num_leaves": 31,
                    })

                mlflow.log_metrics(metrics)

                model_file = f"{model_name}_{fold_name}.joblib"
                joblib.dump(model, model_file)
                mlflow.log_artifact(model_file, artifact_path="model")

                results.append({
                    "fold": fold_name,
                    "model": model_name,
                    **metrics,
                })

                print(
                    f"{fold_name} | {model_name} | "
                    f"MAE: {metrics['mae']:.4f} | "
                    f"RMSE: {metrics['rmse']:.4f} | "
                    f"WAPE: {metrics['wape']:.2f}%"
                )

        print(f"Completed {fold_name}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nAll fold results:")
    print(results_df.to_string(index=False))

    print("\nAverage WAPE by model:")
    print(
        results_df.groupby("model")["wape"]
        .mean()
        .sort_values()
        .to_string()
    )

    print(f"\nResults saved to: {OUTPUT_PATH}")
    print("MLflow tracking database: mlflow.db")
    print(f"Experiment: {EXPERIMENT_NAME}")


if __name__ == "__main__":
    train_and_evaluate()



