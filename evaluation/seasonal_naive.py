from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


FEATURES_PATH = Path("data/processed/hourly_features.parquet")
WAREHOUSE_PATH = Path("data/warehouse/fleetsense.duckdb")
OUTPUT_PATH = Path("evaluation/seasonal_naive_metrics.csv")

FOLDS = {
    "fold_1": ("2025-12-01", "2025-12-07"),
    "fold_2": ("2025-12-08", "2025-12-14"),
    "fold_3": ("2025-12-15", "2025-12-21"),
}


def calculate_metrics(group, fold, segment_type, segment):
    actual = group["trip_count"].to_numpy(dtype=float)
    predicted = group["lag_168h"].to_numpy(dtype=float)

    absolute_errors = np.abs(actual - predicted)

    total_actual = np.sum(actual)
    wape = (
        np.sum(absolute_errors) / total_actual * 100
        if total_actual > 0
        else np.nan
    )

    return {
        "fold": fold,
        "segment_type": segment_type,
        "segment": segment,
        "records": len(group),
        "MAE": np.mean(absolute_errors),
        "RMSE": np.sqrt(np.mean((actual - predicted) ** 2)),
        "WAPE_percent": wape,
    }


def main():
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(FEATURES_PATH)

    if not WAREHOUSE_PATH.exists():
        raise FileNotFoundError(WAREHOUSE_PATH)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Inspect it before replacing."
        )

    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)

    try:
        df = con.execute("""
            SELECT
                f.pickup_date,
                f.pickup_hour,
                f.pickup_zone,
                f.trip_count,
                f.lag_168h,
                z.borough
            FROM read_parquet(?) AS f
            LEFT JOIN dim_zones AS z
                ON f.pickup_zone = z.zone_id
            WHERE f.lag_168h IS NOT NULL
              AND f.pickup_date BETWEEN
                  DATE '2025-12-01' AND DATE '2025-12-21'
            ORDER BY f.pickup_date, f.pickup_zone, f.pickup_hour
        """, [str(FEATURES_PATH)]).df()
    finally:
        con.close()

    df["hour_band"] = pd.cut(
        df["pickup_hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["Night", "Morning", "Afternoon", "Evening"],
    )

    results = []

    for fold, (start, end) in FOLDS.items():
        fold_df = df[
            (df["pickup_date"] >= pd.Timestamp(start))
            & (df["pickup_date"] <= pd.Timestamp(end))
        ].copy()

        if fold_df.empty:
            raise ValueError(f"No records found for {fold}")

        results.append(
            calculate_metrics(fold_df, fold, "overall", "All zones")
        )

        for borough, group in fold_df.groupby("borough", dropna=False):
            results.append(
                calculate_metrics(
                    group, fold, "borough", str(borough)
                )
            )

        for hour_band, group in fold_df.groupby(
            "hour_band", observed=True
        ):
            results.append(
                calculate_metrics(
                    group, fold, "hour_band", str(hour_band)
                )
            )

        print(
            f"{fold}: {start} to {end} | "
            f"{len(fold_df):,} forecast records"
        )

    results_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nSeasonal-naive evaluation completed.")
    print(f"Results saved to: {OUTPUT_PATH}")

    print("\nOverall results:")
    print(
        results_df[
            results_df["segment_type"] == "overall"
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()