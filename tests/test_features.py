from pathlib import Path

import duckdb
import pandas as pd


FEATURES_PATH = Path("data/processed/hourly_features.parquet")
CLEAN_PATH = Path("data/processed/hourly_demand_clean.parquet")


def load_features():
    con = duckdb.connect()
    try:
        return con.execute(
            "SELECT * FROM read_parquet(?)",
            [str(FEATURES_PATH)],
        ).df()
    finally:
        con.close()


def test_feature_dataset_has_unique_keys():
    df = load_features()

    assert not df.duplicated(
        ["pickup_date", "pickup_hour", "pickup_zone"]
    ).any()


def test_lag_168h_matches_previous_week():
    con = duckdb.connect()
    try:
        result = con.execute("""
            SELECT COUNT(*) AS mismatches
            FROM read_parquet(?) AS f
            JOIN read_parquet(?) AS p
              ON p.pickup_zone = f.pickup_zone
             AND p.pickup_hour = f.pickup_hour
             AND p.pickup_date = f.pickup_date - INTERVAL 7 DAY
            WHERE f.lag_168h != p.trip_count
        """, [str(FEATURES_PATH), str(CLEAN_PATH)]).fetchone()

        assert result[0] == 0
    finally:
        con.close()


def test_lag_1h_matches_previous_hour():
    df = load_features()

    sample = df[
        (df["pickup_zone"] == 132)
        & (df["pickup_date"] >= pd.Timestamp("2025-01-02"))
        & (df["pickup_date"] <= pd.Timestamp("2025-01-03"))
    ].sort_values("timestamp")

    previous = sample.iloc[0]
    current = sample.iloc[1]

    assert current["lag_1h"] == previous["trip_count"]


def test_rolling_mean_24h_excludes_current_hour():
    df = load_features()

    row = df[
        (df["pickup_zone"] == 132)
        & (df["timestamp"] == pd.Timestamp("2025-01-08 10:00:00"))
    ].iloc[0]

    previous_24 = df[
        (df["pickup_zone"] == 132)
        & (df["timestamp"] < row["timestamp"])
        & (df["timestamp"] >= row["timestamp"] - pd.Timedelta(hours=24))
    ]["trip_count"]

    assert len(previous_24) == 24
    assert abs(row["rolling_mean_24h"] - previous_24.mean()) < 0.000001


def test_holiday_flags():
    df = load_features()

    new_year = df[
        df["pickup_date"] == pd.Timestamp("2025-01-01")
    ]

    assert new_year["is_holiday"].eq(1).all()

    ordinary_day = df[
        df["pickup_date"] == pd.Timestamp("2025-01-02")
    ]

    assert ordinary_day["is_holiday"].eq(0).all()


def test_weekend_flag():
    df = load_features()

    saturday = df[
        df["pickup_date"] == pd.Timestamp("2025-01-04")
    ]

    assert saturday["is_weekend"].eq(1).all()