# FleetSense – Phase 2: Forecasting Models and Prediction Service

**Client:** Kestrelwing Shuttle Co.  
**Project:** FleetSense – Forecasting Models and Prediction Service  
**Technology:** Python, DuckDB, Pandas, Scikit-learn, LightGBM, MLflow, Streamlit  
**Data:** NYC TLC Yellow Taxi Trip Records (2025)

---

## 1. Project Overview

FleetSense Phase 2 is an hourly demand forecasting project designed to help Kestrelwing Shuttle Co. understand and predict passenger pickup demand across different service zones.

The project uses historical NYC Yellow Taxi trip records to build forecasting features, train machine learning models, compare their performance against a seasonal-naive baseline, and track experiments using MLflow.

The main objective is to produce reliable demand forecasts that can support operational planning and resource allocation.

## 2. Business Objectives

- Forecast hourly pickup demand across service zones.
- Identify demand patterns by zone, weekday, weekend, and hour.
- Compare machine learning models against a seasonal-naive baseline.
- Evaluate model performance using rolling-origin backtesting.
- Track experiments, parameters, metrics, and model artifacts.
- Build a foundation for a prediction API and operational forecasting dashboard.

## 3. Dataset

The project uses the official NYC TLC Yellow Taxi Trip Records for January–December 2025.

**Data source:**  
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

### Processed dataset summary

| Metric | Value |
|---|---:|
| Historical trips | 44,186,070 |
| Hourly zone records | 2,295,120 |
| Service zones with records | 262 |
| Historical period | Jan–Dec 2025 |
| Zero-demand records | 922,836 |

The original trip records are processed using DuckDB and converted into structured hourly demand datasets.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| DuckDB | Data processing and analytical warehouse |
| Pandas | Data manipulation |
| Scikit-learn | Random Forest modelling |
| LightGBM | Gradient boosting model |
| MLflow | Experiment tracking and model artifacts |
| Streamlit | Forecasting dashboard |
| Pytest | Automated testing |
| Git and GitHub | Version control |

## 5. Project Architecture

```text
FleetSense Phase 2
│
├── data/
│   ├── reference/
│   ├── processed/       # Generated datasets
│   └── warehouse/       # DuckDB database
│
├── pipeline/
│   ├── ingest.py
│   ├── build.py
│   └── validate.py
│
├── features/
│   ├── build_dataset.py
│   └── build_features.py
│
├── models/
│   ├── train_models.py
│   ├── train_models_v2.py
│   └── train_models_v2_mlflow.py
│
├── evaluation/
│   ├── seasonal_naive.py
│   ├── segment_evaluation_v2.py
│   └── model evaluation reports
│
├── metrics/
├── sql/
├── dashboard/
├── tests/
├── docs/
│
├── requirements.txt
├── Makefile
└── README.md
```

## 6. Data Processing and Feature Engineering

The hourly demand dataset is aggregated by:

- Pickup date
- Pickup hour
- Pickup zone

Duplicate date-hour-zone groups are aggregated instead of being incorrectly removed.

Missing hourly zone combinations are filled with zero demand.

### Engineered features

- Previous-week demand: `lag_168h`
- Two-week previous demand: `lag_336h`
- Three-week previous demand: `lag_504h`
- Hour of day
- Day of week
- Month
- Weekend indicator
- Public holiday indicator
- Floating holiday indicator
- Pickup zone

Lag features and calendar information are used to capture historical demand patterns and seasonality.

## 7. Forecasting Models

The project evaluates the following forecasting approaches:

### Seasonal Naive Baseline

Uses demand from the same hour in the previous week as the forecast.

### Random Forest

A tree-based ensemble model trained to predict the difference between actual demand and the previous-week demand baseline.

### LightGBM

A gradient boosting model trained using the same residual forecasting approach.

Both machine learning models are evaluated against the seasonal-naive baseline.

## 8. Model Evaluation and Backtesting

Rolling-origin backtesting is performed across three evaluation folds.

| Fold | Evaluation period |
|---|---|
| Fold 1 | Dec 1–7, 2025 |
| Fold 2 | Dec 8–14, 2025 |
| Fold 3 | Dec 15–21, 2025 |

Evaluation metrics include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Weighted Absolute Percentage Error (WAPE)

### Latest MLflow experiment results

Experiment: `FleetSense_Phase2_MultiLag_Forecasting`

| Model | Average WAPE |
|---|---:|
| Seasonal Naive | 28.23% |
| Random Forest | 24.38% |
| LightGBM | 24.33% |

These are averages across the three evaluation folds from the latest tracked experiment.

**Important finding:** The machine learning models improve average WAPE over the baseline, but they do not outperform the baseline in every fold. Model selection must consider performance across individual folds and business segments.

## 9. MLflow Experiment Tracking

MLflow is used to track:

- Model family
- Training parameters
- Evaluation fold
- Training sample size
- Feature count
- Forecast horizon
- Dataset version and SHA-256 checksum
- Evaluation metrics
- Trained model artifacts

Experiment name:

`FleetSense_Phase2_MultiLag_Forecasting`

The trained Random Forest and LightGBM model artifacts are logged in MLflow.

## 10. Current Implementation Status

### Completed

- [x] Historical data processing and hourly demand aggregation
- [x] Multi-lag and calendar feature engineering
- [x] Seasonal-naive baseline
- [x] Random Forest and LightGBM models
- [x] Statsmodels OLS comparison
- [x] Three-fold rolling-origin evaluation
- [x] Segment-level evaluation
- [x] MLflow experiment tracking and model artifacts
- [x] Dataset checksum tracking
- [x] FastAPI prediction service
- [x] Seven-day hourly forecast endpoint
- [x] Four-hour shift forecasts
- [x] Nominal 90% prediction interval calibration
- [x] Streamlit Phase 2 dashboard
- [x] Automated API, feature and metrics tests (13 passed)
- [x] Production model metadata
- [x] Model Card (`docs/model_card.md`)
- [x] Phase 2 findings report

### Pending / In Progress

- [ ] Obtain actual flight-arrival schedule data
- [ ] Confirm the two airport zones designated by the client
- [ ] Integrate scheduled-flight-demand into training and prediction features
- [ ] Independently validate prediction interval coverage
- [ ] Complete final deployment and performance testing

**Flight integration note:** The schedule CSV template and feature-generation scaffold exist, but no actual flight records or confirmed airport-zone configuration are currently available. The production model does not yet use this feature.

**Validation note:** Prediction interval coverage is approximately 90% on the calibration folds. Independent validation remains pending.

## 11. Local Setup

### Prerequisites

- Python 3.11 recommended
- Git
- Windows PowerShell or a compatible terminal

### Clone the repository

```bash
git clone https://github.com/Jishanshk/-FleetSense-Phase-2.git
cd -FleetSense-Phase-2
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the environment (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run automated tests

```bash
python -m pytest tests/ -v
```

### Run the dashboard

```bash
streamlit run dashboard/phase2_app.py
```

Note: The processed datasets, DuckDB warehouse, trained model files, and MLflow database are generated locally and are not committed to GitHub.

## 12. Repository

GitHub:  
https://github.com/Jishanshk/-FleetSense-Phase-2

---

## 13. Project Goal

The overall goal of FleetSense Phase 2 is to develop a reliable and reproducible hourly demand forecasting system that can support better operational planning through historical analytics, machine learning, experiment tracking, and prediction services.