from pathlib import Path

import duckdb


DB_PATH = Path("data/warehouse/fleetsense.duckdb")
OUTPUT_PATH = Path("data/processed/hourly_demand_clean.parquet")


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Warehouse not found: {DB_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Inspect the existing file before replacing it."
        )

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        print("Reading historical hourly demand...")

        original = con.execute("""
            SELECT
                COUNT(*) AS rows,
                SUM(trip_count) AS total_trips
            FROM hourly_demand
        """).fetchone()

        print(f"Original rows: {original[0]:,}")
        print(f"Original trips: {original[1]:,.0f}")

        print("Building complete hourly dataset...")

        output_sql_path = OUTPUT_PATH.resolve().as_posix()

        con.execute(f"""
            COPY (
                WITH aggregated AS (
                    SELECT
                        CAST(pickup_date AS DATE) AS pickup_date,
                        CAST(pickup_hour AS INTEGER) AS pickup_hour,
                        CAST(pickup_zone AS INTEGER) AS pickup_zone,
                        SUM(trip_count)::BIGINT AS trip_count
                    FROM hourly_demand
                    GROUP BY 1, 2, 3
                ),
                dates AS (
                    SELECT CAST(day AS DATE) AS pickup_date
                    FROM generate_series(
                        (SELECT MIN(pickup_date) FROM aggregated),
                        (SELECT MAX(pickup_date) FROM aggregated),
                        INTERVAL 1 DAY
                    ) AS d(day)
                ),
                zones AS (
                    SELECT DISTINCT pickup_zone
                    FROM aggregated
                ),
                complete_grid AS (
                    SELECT
                        d.pickup_date,
                        CAST(h.hour AS INTEGER) AS pickup_hour,
                        z.pickup_zone
                    FROM dates d
                    CROSS JOIN generate_series(0, 23) AS h(hour)
                    CROSS JOIN zones z
                )
                SELECT
                    g.pickup_date,
                    g.pickup_hour,
                    g.pickup_zone,
                    COALESCE(a.trip_count, 0)::BIGINT AS trip_count
                FROM complete_grid g
                LEFT JOIN aggregated a
                    ON g.pickup_date = a.pickup_date
                    AND g.pickup_hour = a.pickup_hour
                    AND g.pickup_zone = a.pickup_zone
                ORDER BY 1, 2, 3
            )
            TO '{output_sql_path}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

        result = con.execute(f"""
            SELECT
                COUNT(*) AS rows,
                COUNT(DISTINCT (
                    pickup_date, pickup_hour, pickup_zone
                )) AS unique_keys,
                SUM(trip_count) AS total_trips,
                MIN(pickup_date) AS first_date,
                MAX(pickup_date) AS last_date
            FROM read_parquet('{output_sql_path}')
        """).fetchone()

        print("\nDataset created successfully!")
        print(f"Output: {OUTPUT_PATH}")
        print(f"Total rows: {result[0]:,}")
        print(f"Unique keys: {result[1]:,}")
        print(f"Total trips: {result[2]:,.0f}")
        print(f"Date range: {result[3]} to {result[4]}")

        assert result[0] == result[1], "Duplicate forecasting keys found!"
        assert result[2] == original[1], "Trip count mismatch!"

    finally:
        con.close()


if __name__ == "__main__":
    main()
