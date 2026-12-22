from pathlib import Path
import pandas as pd

main_path = Path("evaluation/multi_lag_residual_comparison.csv")
ols_path = Path("evaluation/statsmodels_ols_comparison.csv")
output_path = Path("evaluation/final_model_comparison.csv")

if output_path.exists():
    raise FileExistsError(f"{output_path} already exists.")

main = pd.read_csv(main_path)
ols = pd.read_csv(ols_path)

main = main.rename(columns={
    "WAPE_percent": "WAPE_percent",
    "MAE": "MAE",
    "RMSE": "RMSE",
})

main["model"] = main["model"].replace({
    "RandomForestMultiLagResidual": "Random Forest",
    "LightGBMMultiLagResidual": "LightGBM",
    "SeasonalNaive": "Seasonal Naive",
})

main = main[
    ["fold", "model", "train_records", "test_records",
     "MAE", "RMSE", "WAPE_percent"]
].copy()

ols_rows = ols.rename(columns={
    "mae": "MAE",
    "rmse": "RMSE",
    "wape_pct": "WAPE_percent",
}).copy()

ols_rows["model"] = "Statsmodels OLS"
ols_rows = ols_rows[
    ["fold", "model", "train_records", "test_records",
     "MAE", "RMSE", "WAPE_percent"]
]

combined = pd.concat([main, ols_rows], ignore_index=True)

model_order = [
    "Seasonal Naive",
    "Random Forest",
    "LightGBM",
    "Statsmodels OLS",
]

combined["model"] = pd.Categorical(
    combined["model"], categories=model_order, ordered=True
)
combined = combined.sort_values(["fold", "model"]).copy()
combined["model"] = combined["model"].astype(str)

averages = (
    combined.groupby("model", observed=True)
    .agg({
        "train_records": "mean",
        "test_records": "mean",
        "MAE": "mean",
        "RMSE": "mean",
        "WAPE_percent": "mean",
    })
    .reset_index()
)
averages.insert(0, "fold", "AVERAGE")

averages["train_records"] = averages["train_records"].round().astype(int)
averages["test_records"] = averages["test_records"].round().astype(int)

final = pd.concat([combined, averages], ignore_index=True)
final.to_csv(output_path, index=False)

print(final.to_string(index=False))
print(f"\nSaved: {output_path}")
