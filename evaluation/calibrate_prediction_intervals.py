import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = ROOT / "data/processed/hourly_features_v2.parquet"
MODEL_DIR = ROOT
OUTPUT_JSON = ROOT / "evaluation/prediction_interval_calibration.json"
OUTPUT_CSV = ROOT / "evaluation/prediction_interval_calibration.csv"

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

LOWER_QUANTILE = 0.05
UPPER_QUANTILE = 0.95


def load_fold_data(start_date, end_date):
    con = duckdb.connect()

    try:
        df = con.execute(
            """
            SELECT
                pickup_date,
                pickup_hour,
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
            WHERE pickup_date >= CAST(? AS DATE)
              AND pickup_date <= CAST(? AS DATE)
              AND lag_504h IS NOT NULL
            ORDER BY pickup_date, pickup_hour, pickup_zone
            """,
            [
                str(FEATURES_PATH),
                start_date,
                end_date,
            ],
        ).df()
    finally:
        con.close()

    if df.empty:
        raise ValueError(
            f"No test data found between {start_date} and {end_date}"
        )

    return df


def generate_backtest_predictions():
    all_predictions = []

    for fold_name, start_date, end_date in FOLDS:
        model_path = MODEL_DIR / f"LightGBM_{fold_name}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Fold model not found: {model_path}"
            )

        print(f"\nProcessing {fold_name}...")

        model = joblib.load(model_path)
        test_df = load_fold_data(start_date, end_date)

        X_test = test_df[FEATURE_COLUMNS]

        predicted_residual = model.predict(X_test)

        predicted_demand = np.maximum(
            0,
            test_df["lag_168h"].to_numpy() + predicted_residual,
        )

        result = test_df[
            ["pickup_date", "pickup_hour", "pickup_zone"]
        ].copy()

        result["fold"] = fold_name
        result["actual"] = test_df["trip_count"].to_numpy()
        result["predicted"] = predicted_demand

        all_predictions.append(result)

        print(f"Test rows: {len(result):,}")

        del model, test_df, X_test, predicted_residual

    return pd.concat(all_predictions, ignore_index=True)


def make_four_hour_predictions(hourly_df):
    df = hourly_df.copy()

    df["shift_start_hour"] = (
        df["pickup_hour"].astype(int) // 4
    ) * 4

    shifts = (
        df.groupby(
            [
                "fold",
                "pickup_zone",
                "pickup_date",
                "shift_start_hour",
            ],
            as_index=False,
        )
        .agg(
            actual=("actual", "sum"),
            predicted=("predicted", "sum"),
        )
    )

    return shifts


def calculate_interval_metrics(df, level):
    actual = df["actual"].to_numpy(dtype=float)
    predicted = df["predicted"].to_numpy(dtype=float)

    errors = actual - predicted

    lower_error = float(
        np.quantile(errors, LOWER_QUANTILE)
    )

    upper_error = float(
        np.quantile(errors, UPPER_QUANTILE)
    )

    lower = np.maximum(0, predicted + lower_error)
    upper = np.maximum(0, predicted + upper_error)

    covered = (actual >= lower) & (actual <= upper)

    return {
        "level": level,
        "samples": int(len(df)),
        "lower_error_q05": lower_error,
        "upper_error_q95": upper_error,
        "empirical_coverage_pct": float(
            np.mean(covered) * 100
        ),
        "mean_interval_width": float(
            np.mean(upper - lower)
        ),
    }


def main():
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURES_PATH}"
        )

    if OUTPUT_JSON.exists() or OUTPUT_CSV.exists():
        raise FileExistsError(
            "Calibration output already exists. "
            "Preserve existing results; do not overwrite."
        )

    print("Generating held-out LightGBM predictions...")

    hourly = generate_backtest_predictions()

    four_hour = make_four_hour_predictions(hourly)

    hourly_metrics = calculate_interval_metrics(
        hourly,
        "hourly",
    )

    four_hour_metrics = calculate_interval_metrics(
        four_hour,
        "four_hour_shift",
    )

    summary_rows = []

    for level, df, pooled_metrics in [
        ("hourly", hourly, hourly_metrics),
        ("four_hour_shift", four_hour, four_hour_metrics),
    ]:
        summary_rows.append({
            **pooled_metrics,
            "fold": "pooled",
        })

        lower_error = pooled_metrics["lower_error_q05"]
        upper_error = pooled_metrics["upper_error_q95"]

        for fold_name in [fold[0] for fold in FOLDS]:
            fold_df = df[df["fold"] == fold_name]

            actual = fold_df["actual"].to_numpy(dtype=float)
            predicted = fold_df["predicted"].to_numpy(dtype=float)

            lower = np.maximum(0, predicted + lower_error)
            upper = np.maximum(0, predicted + upper_error)

            covered = (actual >= lower) & (actual <= upper)

            summary_rows.append({
                "level": level,
                "fold": fold_name,
                "samples": int(len(fold_df)),
                "lower_error_q05": lower_error,
                "upper_error_q95": upper_error,
                "empirical_coverage_pct": float(
                    np.mean(covered) * 100
                ),
                "mean_interval_width": float(
                    np.mean(upper - lower)
                ),
            })

    summary = pd.DataFrame(summary_rows)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(OUTPUT_CSV, index=False)

    calibration = {
        "method": (
            "Pooled held-out LightGBM residual quantiles. "
            "Actual minus predicted errors; 5th and 95th percentiles."
        ),
        "nominal_coverage_pct": 90.0,
        "folds": [
            {
                "name": name,
                "start": start,
                "end": end,
            }
            for name, start, end in FOLDS
        ],
        "hourly": hourly_metrics,
        "four_hour_shift": four_hour_metrics,
        "note": (
            "Coverage is measured on the same pooled held-out folds "
            "used to estimate the interval quantiles. It is calibration "
            "coverage, not independent final validation."
        ),
    }

    OUTPUT_JSON.write_text(
        json.dumps(calibration, indent=4),
        encoding="utf-8",
    )

    print("\nCALIBRATION RESULTS")
    print("===================")
    print(summary.to_string(index=False))

    print("\nSaved files:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    main()
