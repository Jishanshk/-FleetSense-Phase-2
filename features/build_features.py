
from pathlib import Path

import duckdb
import pandas as pd


INPUT_PATH = Path("data/processed/hourly_demand_clean.parquet")
OUTPUT_PATH = Path("data/processed/hourly_features_v2.parquet")


def build_features() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input dataset not found: {INPUT_PATH}")

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Inspect it before replacing."
        )

    print("Reading clean hourly dataset...")

    con = duckdb.connect()
    try:
        df = con.execute("""
            SELECT
                pickup_date,
                pickup_hour,
                pickup_zone,
                trip_count
            FROM read_parquet(?)
            ORDER BY pickup_zone, pickup_date, pickup_hour
        """, [str(INPUT_PATH)]).df()
    finally:
        con.close()

    print(f"Loaded {len(df):,} rows.")

    df["timestamp"] = (
        pd.to_datetime(df["pickup_date"])
        + pd.to_timedelta(df["pickup_hour"], unit="h")
    )

    df = df.sort_values(
        ["pickup_zone", "timestamp"]
    ).reset_index(drop=True)

    grouped = df.groupby("pickup_zone", sort=False)["trip_count"]

    print("Creating historical lag features...")

    df["lag_1h"] = grouped.shift(1)
    df["lag_24h"] = grouped.shift(24)
    df["lag_168h"] = grouped.shift(168)
    df["lag_336h"] = grouped.shift(336)
    df["lag_504h"] = grouped.shift(504)

    print("Creating rolling features...")

    df["rolling_mean_24h"] = grouped.transform(
        lambda s: s.shift(1).rolling(24, min_periods=24).mean()
    )

    df["rolling_mean_168h"] = grouped.transform(
        lambda s: s.shift(1).rolling(168, min_periods=168).mean()
    )

    print("Creating calendar features...")

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype("int8")

    print("Adding NYC public-holiday features...")

    regular_holiday_dates = pd.to_datetime([
        "2025-01-01",
        "2025-01-20",
        "2025-02-17",
        "2025-05-26",
        "2025-06-19",
        "2025-07-04",
        "2025-09-01",
        "2025-10-13",
        "2025-11-04",
        "2025-11-11",
        "2025-11-27",
        "2025-12-25",
    ]).date

    floating_holiday_dates = pd.to_datetime([
        "2025-02-12"
    ]).date

    pickup_dates = pd.to_datetime(df["pickup_date"]).dt.date

    df["is_holiday"] = (
        pickup_dates.isin(regular_holiday_dates).astype("int8")
    )

    df["is_floating_holiday"] = (
        pickup_dates.isin(floating_holiday_dates).astype("int8")
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False, compression="zstd")

    print("\nV2 feature dataset created successfully!")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Rows: {len(df):,}")
    print(f"Zones: {df['pickup_zone'].nunique():,}")
    print(f"Columns: {len(df.columns)}")


if __name__ == "__main__":
    build_features()
