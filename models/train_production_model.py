from pathlib import Path
import hashlib
import json

import duckdb
import joblib
import pandas as pd
from lightgbm import LGBMRegressor

FEATURES_PATH = Path("data/processed/hourly_features_v2.parquet")
MODEL_PATH = Path("models/LightGBM_production.joblib")
METADATA_PATH = Path("models/production_model_metadata.json")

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


def main():
    if MODEL_PATH.exists() or METADATA_PATH.exists():
        raise FileExistsError(
            "Production model or metadata already exists. "
            "Existing files will not be overwritten."
        )

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(FEATURES_PATH)

    print("Loading historical feature dataset...")

    con = duckdb.connect()
    try:
        df = con.execute(
            "SELECT * FROM read_parquet(?)",
            [str(FEATURES_PATH)],
        ).df()
    finally:
        con.close()

    df["pickup_date"] = pd.to_datetime(df["pickup_date"])

    df = df.dropna(
        subset=FEATURE_COLUMNS + ["trip_count"]
    ).copy()

    print(f"Valid historical rows: {len(df):,}")

    if len(df) < SAMPLE_SIZE:
        raise ValueError("Not enough valid rows for training.")

    train_df = df.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = (
        train_df["trip_count"] - train_df["lag_168h"]
    )

    print("Training final LightGBM model...")

    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=RANDOM_STATE,
        verbosity=-1,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    joblib.dump(model, MODEL_PATH)

    dataset_hash = hashlib.sha256(
        FEATURES_PATH.read_bytes()
    ).hexdigest()

    metadata = {
        "model_name": "LightGBM production",
        "model_type": "LGBMRegressor",
        "dataset": str(FEATURES_PATH),
        "dataset_sha256": dataset_hash,
        "training_rows": len(train_df),
        "available_valid_rows": len(df),
        "training_start": str(df["pickup_date"].min().date()),
        "training_end": str(df["pickup_date"].max().date()),
        "features": FEATURE_COLUMNS,
        "target": "trip_count - lag_168h",
        "random_state": RANDOM_STATE,
        "forecast_horizon": "7 days",
        "historical_data_only": True,
    }

    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nProduction model saved:", MODEL_PATH)
    print("Metadata saved:", METADATA_PATH)
    print("Training rows:", len(train_df))
    print("Dataset SHA256:", dataset_hash)
    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
