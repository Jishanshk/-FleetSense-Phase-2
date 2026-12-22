# FleetSense Phase 2 – Model Findings Report

## 1. Executive Summary

FleetSense Phase 2 implements a demand forecasting solution using LightGBM, Random Forest and Statsmodels OLS.

The models were evaluated against a Seasonal Naive baseline using three chronological rolling-origin folds.

Key findings:

- LightGBM achieved the lowest average WAPE of 23.66%.
- Random Forest achieved an average WAPE of 24.27%.
- Statsmodels OLS achieved an average WAPE of 24.87%.
- Seasonal Naive achieved an average WAPE of 28.23%.

LightGBM is the best-performing model by average WAPE across these three evaluation folds.

## 2. Evaluation Methodology

- Feature dataset: `data/processed/hourly_features_v2.parquet`
- Training sample: 100,000 records per fold.
- Test sample: 44,016 records per fold.
- Training sample random state: 42.
- Evaluation metric: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Weighted Absolute Percentage Error (WAPE).
- Evaluation strategy: Three chronological rolling-origin folds.

### Evaluation periods

| Fold | Test period |
|---|---|
| Fold 1 | 1–7 December 2025 |
| Fold 2 | 8–14 December 2025 |
| Fold 3 | 15–21 December 2025 |

## 3. Model Comparison

### Average results

| Model | Average MAE | Average RMSE | Average WAPE |
|---|---:|---:|---:|
| LightGBM | 5.62 | 16.39 | 23.66% |
| Random Forest | 5.77 | 17.07 | 24.27% |
| Statsmodels OLS | 5.93 | 17.53 | 24.87% |
| Seasonal Naive | 6.66 | 20.66 | 28.23% |

### WAPE by fold

| Model | Fold 1 | Fold 2 | Fold 3 |
|---|---:|---:|---:|
| Seasonal Naive | 42.72% | 19.77% | 22.20% |
| Random Forest | 28.33% | 23.81% | 20.66% |
| LightGBM | 26.86% | 21.24% | 22.90% |
| Statsmodels OLS | 27.85% | 27.09% | 19.67% |

### Findings

1. LightGBM achieved the best average WAPE among the four evaluated approaches.
2. Random Forest performed best in Fold 3 among the machine-learning models.
3. Statsmodels OLS performed better than the Seasonal Naive baseline overall, but not in Fold 2.
4. Seasonal Naive remained competitive in Fold 2, showing that model performance varies across evaluation periods.

## 4. Model Features

The forecasting models use the following ten features:

- Pickup zone
- Demand lag at 168 hours
- Demand lag at 336 hours
- Demand lag at 504 hours
- Hour
- Day of week
- Month
- Weekend indicator
- Holiday indicator
- Floating holiday indicator

The LightGBM and Random Forest models use residual learning with the 168-hour seasonal lag as the baseline.

Statsmodels OLS was evaluated as a statistical regression model using the same feature set and residual target.

## 5. Prediction Service

The Phase 2 FastAPI service provides:

- Seven-day hourly demand forecasts.
- Four-hour shift demand forecasts.
- Zone selection across 262 available zones.
- Holiday and floating-holiday inputs.
- Calibrated 90% nominal prediction intervals.
- Health and zone information endpoints.
- Interactive API documentation through Swagger UI.

The Streamlit dashboard consumes the prediction API and displays hourly and four-hour forecasts.

## 6. Prediction Interval Calibration

The current calibration experiment reported:

| Forecast level | Samples | Empirical coverage |
|---|---:|---:|
| Hourly | 132,048 | 90.00% |
| Four-hour shifts | 33,012 | 90.00% |

These coverage values were measured on the pooled held-out folds used to estimate the interval quantiles. They should be treated as calibration results, not independent final validation.

## 7. Limitations and Pending Work

- The evaluation covers three test weeks from December 2025.
- Training uses a 100,000-record sample per fold rather than the complete historical dataset.
- Performance varies between folds and zones.
- Completed-trip data does not capture unserved ride requests or actual vehicle availability.
- Prediction interval coverage needs independent validation.
- The client-required separate flight-arrival schedule table and scheduled-flight-demand feature still require the actual supplied schedule data and confirmation of the designated airport zones.

## 8. Conclusion

LightGBM achieved the strongest average forecasting performance in the current three-fold evaluation, with 23.66% WAPE.

The project also includes a Random Forest comparison, a Statsmodels OLS statistical baseline, a FastAPI forecasting service, four-hour shift forecasts, calibrated prediction intervals and a Streamlit dashboard.

Further work should focus on the airport flight-arrival integration, independent prediction interval validation and additional evaluation across different demand periods.
