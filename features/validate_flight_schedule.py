from pathlib import Path
import pandas as pd

PATH = Path("data/reference/flight_schedules/flight_arrivals.csv")
REQUIRED = {"flight_id", "airport_zone", "scheduled_arrival"}
AIRPORT_CANDIDATES = {1, 132, 138}


def validate_schedule():
    df = pd.read_csv(PATH)

    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df.empty:
        print("Schema valid, but no flight records are available yet.")
        print("Actual flight data is required before model integration.")
        return

    if df[list(REQUIRED)].isnull().any().any():
        raise ValueError("Missing values found in required columns.")

    df["airport_zone"] = pd.to_numeric(
        df["airport_zone"], errors="raise"
    ).astype(int)

    df["scheduled_arrival"] = pd.to_datetime(
        df["scheduled_arrival"], errors="raise"
    )

    if not df["airport_zone"].isin(AIRPORT_CANDIDATES).all():
        raise ValueError("Unknown airport zone ID found.")

    if df["flight_id"].duplicated().any():
        raise ValueError("Duplicate flight IDs found.")

    print("Flight schedule validation passed.")
    print("Records:", len(df))
    print("Airport zones:", sorted(df["airport_zone"].unique()))


if __name__ == "__main__":
    validate_schedule()
