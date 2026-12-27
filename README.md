# Bike Sharing Demand Forecasting

End-to-end time series portfolio project predicting daily bike rentals (`cnt`) using chronological validation and baseline/ML models.

## Current Status
- Loaded `day.csv` (731 daily records, 2011-01-01 to 2012-12-31, 0 missing calendar days).
- Completed initial EDA: annual seasonality, upward trend from 2011 to 2012, sharp weather-related drops, and opposite weekday/weekend patterns for `registered` vs `casual` users.
- Built a 90-day holdout split (`2012-10-03` onward) and evaluated the naive `Lag-7` baseline (`MAE = 1450.5`, `RMSE = 2045.9`).