# FleetSense Phase 2 – Model Card

## 1. Model Overview

- Model: LightGBM production
- Type: LGBMRegressor
- Artifact: models/LightGBM_production.joblib
- Forecast horizon: 7 days
- Target: trip_count - lag_168h
- Training rows: 100,000
- Random state: 42

The model predicts demand residuals against the previous week's demand baseline.

## 2. Dataset

- Source: NYC TLC Yellow Taxi Trip Records (2025)
- Dataset: data/processed/hourly_features_v2.parquet
- Training period: 2025-01-22 to 2025-12-31
- Available valid rows: 2,163,072
- Historical data only: Yes

Dataset SHA-256:

f6778ddd7e856d8ffb1ddd8d83beb730bc7197052bde4b2f2754a752a93bcbfb

## 3. Input Features

1. pickup_zone
2. lag_168h
3. lag_336h
4. lag_504h
5. hour
6. day_of_week
7. month
8. is_weekend
9. is_holiday
10. is_floating_holiday

## 4. Evaluation Results

Three-fold rolling-origin comparison:

| Model | Average WAPE |
|---|---:|
| LightGBM | 23.66% |
| Random Forest | 24.27% |
| Seasonal Naive | 28.23% |
| Statsmodels OLS | 24.87% |

LightGBM achieved the best average WAPE in this comparison. These results represent the evaluation experiment, not a separately measured score for the saved production artifact.

## 5. Prediction Intervals

- Nominal coverage: 90%
- Hourly empirical calibration coverage: approximately 90%
- Four-hour empirical calibration coverage: approximately 90%

Coverage was measured on the same pooled held-out folds used to estimate interval quantiles. Independent validation remains pending.

## 6. Intended Use

- Seven-day hourly pickup-demand forecasting.
- Four-hour shift demand summaries.
- Operational planning and resource allocation.
- Forecast visualization through the Streamlit dashboard.

Predictions should support, not replace, operational judgment.

## 7. Limitations

- Completed trips do not capture unserved ride requests.
- Actual vehicle availability is not represented.
- Flight-arrival schedules are not integrated yet.
- The two designated airport zones require confirmation.
- The current production model does not use scheduled_flight_demand.
- Independent prediction-interval validation remains pending.
- Performance can vary across zones and demand periods.

## 8. Deployment

- API: FastAPI
- API documentation: /docs
- Dashboard: Streamlit
- Model artifact: models/LightGBM_production.joblib
- Metadata: models/production_model_metadata.json

## 9. Reproducibility

The dataset checksum and training configuration are recorded in production_model_metadata.json.

The production model should only be replaced after candidate evaluation and validation.

## 10. Status

Production model documented. Flight-schedule integration and independent prediction-interval validation remain pending.
