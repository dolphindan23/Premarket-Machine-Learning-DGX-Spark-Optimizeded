# Changelog

All notable changes to PreMarketML will be documented in this file.

## [2025-12-31] - Forecasting Stability Release

### Fixed
- **Ensemble/Tree Future Forecasting**: Fixed input shapes for all model types (deep models use `(1, lookback, 1)`, tree models use `(1, lookback)` flat array)
- **Ensemble Uncertainty**: Now uses weighted RMS formula `sqrt(sum((w_i * std_i)^2))` for proper uncertainty aggregation

### Added
- **Volatility-Aware Clamps**: Recursive rollout now clamps each step to ±3σ of recent volatility to prevent prediction explosion
- **Calibrated Uncertainty**: MC Dropout for deep models with dropout support; residual-based fallback uncertainty for tree models
- **Baseline Gating**: Added `beats_baseline` flag and `baseline_warning` to forecast output; UI surfaces warning when model shows minimal deviation from persistence baseline
- **Regression Tests**: Added `tests/test_forecast_models.py` validating lstm, xgboost, random_forest, and ensemble model types

### Technical Details
- Per-submodel dropout detection prevents redundant MC sampling on deterministic tree models
- Ensemble weighting consistent between in-sample and out-of-sample forecasting
- Scalar conversion fix ensures `pred_mean` is always a float before inverse transform
