import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import duckdb
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = ROOT / "data/processed/hourly_features_v2.parquet"
MODEL_PATH = ROOT / "models/LightGBM_production.joblib"
ZONE_PATH = ROOT / "data/reference/taxi_zone_lookup.csv"
CALIBRATION_PATH = ROOT / "evaluation/prediction_interval_calibration.json"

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

app = FastAPI(
    title="FleetSense Prediction Service",
    description=(
        "Seven-day hourly and four-hour shift demand forecasting "
        "using the trained LightGBM model with calibrated "
        "90% prediction intervals."
    ),
    version="2.0.0",
)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    zone_id: int = Field(ge=1, description="NYC taxi pickup zone ID")
    forecast_start: Optional[date] = Field(
        default=None,
        description="Forecast start date. Defaults to the first date after historical data.",
    )
    holiday_dates: list[date] = Field(
        default_factory=list,
        description="Regular holiday dates supplied by the API caller.",
    )
    floating_holiday_dates: list[date] = Field(
        default_factory=list,
        description="Floating holiday dates supplied by the API caller.",
    )


# Load production model.
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not FEATURES_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {FEATURES_PATH}")

if not ZONE_PATH.exists():
    raise FileNotFoundError(f"Zone lookup not found: {ZONE_PATH}")

if not CALIBRATION_PATH.exists():
    raise FileNotFoundError(
        f"Prediction interval calibration not found: {CALIBRATION_PATH}"
    )

MODEL = joblib.load(MODEL_PATH)

if list(MODEL.feature_name_) != FEATURE_COLUMNS:
    raise ValueError("Production model feature columns do not match API features.")

# Load interval calibration.
with open(CALIBRATION_PATH, "r", encoding="utf-8") as file:
    CALIBRATION = json.load(file)

HOURLY_LOWER_ERROR = float(
    CALIBRATION["hourly"]["lower_error_q05"]
)
HOURLY_UPPER_ERROR = float(
    CALIBRATION["hourly"]["upper_error_q95"]
)

SHIFT_LOWER_ERROR = float(
    CALIBRATION["four_hour_shift"]["lower_error_q05"]
)
SHIFT_UPPER_ERROR = float(
    CALIBRATION["four_hour_shift"]["upper_error_q95"]
)

NOMINAL_COVERAGE = float(
    CALIBRATION["nominal_coverage_pct"]
)

if not (
    HOURLY_LOWER_ERROR <= HOURLY_UPPER_ERROR
    and SHIFT_LOWER_ERROR <= SHIFT_UPPER_ERROR
):
    raise ValueError("Invalid prediction interval calibration values.")

# Load zone lookup.
zone_df = pd.read_csv(ZONE_PATH)

con = duckdb.connect()

try:
    model_zone_df = con.execute(
        """
        SELECT DISTINCT pickup_zone
        FROM read_parquet(?)
        ORDER BY pickup_zone
        """,
        [str(FEATURES_PATH)],
    ).df()

    latest_row = con.execute(
        """
        SELECT pickup_date, pickup_hour
        FROM read_parquet(?)
        ORDER BY pickup_date DESC, pickup_hour DESC
        LIMIT 1
        """,
        [str(FEATURES_PATH)],
    ).df()
finally:
    con.close()

if latest_row.empty:
    raise ValueError("Historical dataset is empty.")

LAST_TIMESTAMP = (
    pd.Timestamp(latest_row.iloc[0]["pickup_date"])
    + pd.Timedelta(hours=int(latest_row.iloc[0]["pickup_hour"]))
)

NEXT_TIMESTAMP = LAST_TIMESTAMP + pd.Timedelta(hours=1)

if NEXT_TIMESTAMP.hour != 0:
    raise ValueError("Historical data does not end at midnight boundary.")

DEFAULT_FORECAST_DATE = NEXT_TIMESTAMP.date()

MODEL_ZONE_IDS = set(model_zone_df["pickup_zone"].astype(int).tolist())

zone_df["LocationID"] = zone_df["LocationID"].astype(int)
zone_df[["Zone", "Borough"]] = zone_df[["Zone", "Borough"]].fillna("Unknown")
ZONE_LOOKUP = zone_df.set_index("LocationID").to_dict("index")

ZONE_DETAILS = {}

for zone_id in MODEL_ZONE_IDS:
    info = ZONE_LOOKUP.get(zone_id, {})

    ZONE_DETAILS[zone_id] = {
        "zone_id": zone_id,
        "zone_name": info.get("Zone", "Unknown"),
        "borough": info.get("Borough", "Unknown"),
    }


@app.get("/")
def root():
    return {
        "service": "FleetSense Prediction Service",
        "version": "2.0.0",
        "status": "running",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "LightGBM production",
        "model_loaded": MODEL is not None,
        "intervals_calibrated": True,
        "nominal_interval_coverage_pct": NOMINAL_COVERAGE,
        "available_zones": len(MODEL_ZONE_IDS),
        "last_historical_timestamp": LAST_TIMESTAMP.isoformat(),
        "default_forecast_start": str(DEFAULT_FORECAST_DATE),
    }


@app.get("/zones")
def get_zones():
    return {
        "total_zones": len(ZONE_DETAILS),
        "zones": [
            ZONE_DETAILS[zone_id]
            for zone_id in sorted(ZONE_DETAILS)
        ],
    }


def load_zone_history(zone_id: int):
    con = duckdb.connect()

    try:
        history = con.execute(
            """
            SELECT
                pickup_date,
                pickup_hour,
                trip_count
            FROM read_parquet(?)
            WHERE pickup_zone = ?
            ORDER BY pickup_date DESC, pickup_hour DESC
            LIMIT 504
            """,
            [str(FEATURES_PATH), zone_id],
        ).df()
    finally:
        con.close()

    if len(history) != 504:
        raise ValueError(
            f"Zone {zone_id} does not have 504 historical hourly records."
        )

    history["timestamp"] = (
        pd.to_datetime(history["pickup_date"])
        + pd.to_timedelta(history["pickup_hour"], unit="h")
    )

    history = history.sort_values("timestamp")

    history_map = {
        row.timestamp: float(row.trip_count)
        for row in history.itertuples()
    }

    return history_map


def generate_hourly_forecast(request: ForecastRequest):
    zone_id = request.zone_id

    history_map = load_zone_history(zone_id)

    forecast_start = pd.Timestamp(request.forecast_start)

    feature_rows = []
    timestamps = []

    for hour_offset in range(168):
        current_time = forecast_start + pd.Timedelta(hours=hour_offset)

        lag_168_time = current_time - pd.Timedelta(hours=168)
        lag_336_time = current_time - pd.Timedelta(hours=336)
        lag_504_time = current_time - pd.Timedelta(hours=504)

        required_times = [
            lag_168_time,
            lag_336_time,
            lag_504_time,
        ]

        if any(timestamp not in history_map for timestamp in required_times):
            raise ValueError(
                f"Missing historical lag data for {current_time}."
            )

        lag_168 = history_map[lag_168_time]
        lag_336 = history_map[lag_336_time]
        lag_504 = history_map[lag_504_time]

        feature_rows.append({
            "pickup_zone": zone_id,
            "lag_168h": lag_168,
            "lag_336h": lag_336,
            "lag_504h": lag_504,
            "hour": current_time.hour,
            "day_of_week": current_time.dayofweek,
            "month": current_time.month,
            "is_weekend": int(current_time.dayofweek in [5, 6]),
            "is_holiday": int(
                current_time.date() in request.holiday_dates
            ),
            "is_floating_holiday": int(
                current_time.date() in request.floating_holiday_dates
            ),
        })

        timestamps.append(current_time)

    X = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)

    predicted_residuals = MODEL.predict(X)

    hourly_results = []

    for timestamp, features, residual in zip(
        timestamps, feature_rows, predicted_residuals
    ):
        baseline = features["lag_168h"]

        predicted_demand = max(
            0.0,
            baseline + float(residual),
        )

        lower_bound = max(
            0.0,
            predicted_demand + HOURLY_LOWER_ERROR,
        )

        upper_bound = max(
            0.0,
            predicted_demand + HOURLY_UPPER_ERROR,
        )

        hourly_results.append({
            "timestamp": timestamp.isoformat(),
            "hour": timestamp.hour,
            "seasonal_naive_prediction": round(baseline, 2),
            "predicted_trips": round(predicted_demand, 2),
            "prediction_interval": {
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
                "nominal_coverage_pct": NOMINAL_COVERAGE,
            },
        })

    return hourly_results


@app.post("/forecast")
def forecast(request: ForecastRequest):
    if request.zone_id not in MODEL_ZONE_IDS:
        raise HTTPException(
            status_code=404,
            detail=f"Zone {request.zone_id} is not available in the model dataset.",
        )

    forecast_start = request.forecast_start or DEFAULT_FORECAST_DATE

    if forecast_start != DEFAULT_FORECAST_DATE:
        raise HTTPException(
            status_code=400,
            detail=(
                f"This historical model currently supports forecasts "
                f"starting on {DEFAULT_FORECAST_DATE} only."
            ),
        )

    try:
        hourly = generate_hourly_forecast(
            request.model_copy(update={"forecast_start": forecast_start})
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    four_hour_shifts = []

    for index in range(0, len(hourly), 4):
        block = hourly[index:index + 4]

        baseline_total = sum(
            item["seasonal_naive_prediction"] for item in block
        )

        predicted_total = sum(
            item["predicted_trips"] for item in block
        )

        lower_bound = max(
            0.0,
            predicted_total + SHIFT_LOWER_ERROR,
        )

        upper_bound = max(
            0.0,
            predicted_total + SHIFT_UPPER_ERROR,
        )

        four_hour_shifts.append({
            "period_start": block[0]["timestamp"],
            "period_end_exclusive": (
                datetime.fromisoformat(block[-1]["timestamp"])
                + timedelta(hours=1)
            ).isoformat(),
            "seasonal_naive_prediction": round(baseline_total, 2),
            "predicted_trips": round(predicted_total, 2),
            "prediction_interval": {
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
                "nominal_coverage_pct": NOMINAL_COVERAGE,
            },
        })

    return {
        "model": "LightGBM production",
        "zone": ZONE_DETAILS[request.zone_id],
        "forecast_start": str(forecast_start),
        "forecast_days": 7,
        "hourly_record_count": len(hourly),
        "four_hour_shift_count": len(four_hour_shifts),
        "prediction_interval_status": "Calibrated",
        "prediction_interval_nominal_coverage_pct": NOMINAL_COVERAGE,
        "calibration_method": CALIBRATION["method"],
        "calibration_note": CALIBRATION["note"],
        "hourly_empirical_calibration_coverage_pct": (
            CALIBRATION["hourly"]["empirical_coverage_pct"]
        ),
        "four_hour_empirical_calibration_coverage_pct": (
            CALIBRATION["four_hour_shift"]["empirical_coverage_pct"]
        ),
        "holiday_note": (
            "Holiday flags are zero unless dates are supplied in the request."
        ),
        "hourly_forecasts": hourly,
        "four_hour_shift_forecasts": four_hour_shifts,
    }
