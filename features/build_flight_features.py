from pathlib import Path
import pandas as pd

SCHEDULE_PATH = Path("data/reference/flight_schedules/flight_arrivals.csv")
OUTPUT_PATH = Path("data/processed/flight_demand_features.parquet")

def main():
    df = pd.read_csv(SCHEDULE_PATH)

    required = {"flight_id", "airport_zone", "scheduled_arrival"}
    if not required.issubset(df.columns):
        raise ValueError(f"Required columns: {sorted(required)}")

    if df.empty:
        raise ValueError(
            "Flight schedule is empty. Add actual arrival records first."
        )

    df["airport_zone"] = pd.to_numeric(
        df["airport_zone"], errors="raise"
    ).astype(int)

    df["scheduled_arrival"] = pd.to_datetime(
        df["scheduled_arrival"], errors="raise"
    )

    if df[list(required)].isnull().any().any():
        raise ValueError("Missing required values.")

    if df["flight_id"].duplicated().any():
        raise ValueError("Duplicate flight IDs found.")

    if not df["airport_zone"].isin({1, 132, 138}).all():
        raise ValueError("Unrecognized airport zone.")

    df["pickup_date"] = df["scheduled_arrival"].dt.date
    df["pickup_hour"] = df["scheduled_arrival"].dt.hour

    features = (
        df.groupby(
            ["pickup_date", "pickup_hour", "airport_zone"],
            as_index=False
        )
        .agg(scheduled_flight_demand=("flight_id", "nunique"))
        .rename(columns={"airport_zone": "pickup_zone"})
    )

    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUTPUT_PATH, index=False)

    print("Flight demand features created:", OUTPUT_PATH)
    print("Rows:", len(features))

if __name__ == "__main__":
    main()
