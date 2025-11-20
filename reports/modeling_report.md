# Modeling & Hyperparameter Tuning Report

## Objective
Build models to predict final grade `G3` and select the best model using cross-validated RMSE.

## Baselines
- DummyRegressor (mean)
- Ridge Regression — strong linear baseline

## Advanced Models Evaluated
- RandomForestRegressor
- GradientBoostingRegressor
- XGBoostRegressor
- LightGBMRegressor (optional)

## Cross-Validation
5-fold cross-validation, scoring with RMSE (neg_root_mean_squared_error).

## Hyperparameter Tuning
Used RandomizedSearchCV with reasonable search spaces for RF, GBM, and XGBoost. XGBoost produced the best RMSE (~2.31) and R2 (~0.89).

## Final Model
Selected: XGBoostRegressor inside an sklearn Pipeline. Saved as `models/final_pipeline.joblib`.

## Notes
- Keep search spaces moderate to avoid long runtimes.
- Feature engineering and prior grades (G1/G2) are the most impactful.
