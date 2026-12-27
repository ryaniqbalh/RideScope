"""Reproduce the Group 8 Step 3 forecast. Optional, not run by Streamlit."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

DATA = Path(__file__).resolve().parent / "data"
df = pd.read_csv(DATA / "hour.csv")
df["dteday_dt"] = pd.to_datetime(df["dteday"])
# 1. Aggregate hour.csv into 24 monthly totals
monthly_df = (
    df.groupby(df["dteday_dt"].dt.to_period("M"))["cnt"]
    .sum()
    .reset_index()
    .rename(columns={"dteday_dt": "month_period", "cnt": "monthly_cnt"})
)
monthly_df["date"] = monthly_df["month_period"].dt.to_timestamp()
monthly_df["year"] = monthly_df["date"].dt.year
monthly_df["month"] = monthly_df["date"].dt.month

# 2. Validation split: 18 months train (2011-01..2012-06), 6 months validation (2012-07..2012-12)
y_all = monthly_df["monthly_cnt"].values.astype(float)
y_ts_train = y_all[:18]
y_ts_val = y_all[18:]


def fit_holt_winters(series):
    """Fits additive Holt-Winters safely even when len(series) < 24 (e.g. 18-month validation train)."""
    try:
        return ExponentialSmoothing(
            series, trend="add", seasonal="add", seasonal_periods=12, initialization_method="estimated"
        ).fit(optimized=True)
    except ValueError:
        init_level = float(np.mean(series[:12]))
        init_trend = (
            float((np.mean(series[12:]) - np.mean(series[: len(series) - 12])) / 12.0)
            if len(series) > 12
            else 0.0
        )
        init_seas = (series[:12] - init_level).tolist()
        return ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=12,
            initialization_method="known",
            initial_level=init_level,
            initial_trend=init_trend,
            initial_seasonal=init_seas,
        ).fit(optimized=True)


# Method 1: Seasonal Naive on validation window (months 19-24 use months 7-12)
val_pred_snaive = y_ts_train[6:12]

# Method 2: Holt-Winters on validation window
hw_val_fit = fit_holt_winters(y_ts_train)
val_pred_hw = hw_val_fit.forecast(6)


def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0


ts_val_table = pd.DataFrame(
    {
        "Forecasting Method": ["1. Seasonal Naive Forecasting", "2. Holt-Winters Exponential Smoothing"],
        "Val MAE": [
            round(mean_absolute_error(y_ts_val, val_pred_snaive), 1),
            round(mean_absolute_error(y_ts_val, val_pred_hw), 1),
        ],
        "Val RMSE": [
            round(np.sqrt(mean_squared_error(y_ts_val, val_pred_snaive)), 1),
            round(np.sqrt(mean_squared_error(y_ts_val, val_pred_hw)), 1),
        ],
        "Val MAPE (%)": [
            round(mape(y_ts_val, val_pred_snaive), 2),
            round(mape(y_ts_val, val_pred_hw), 2),
        ],
    }
)
# 3. Retrain on all 24 months & forecast next 6 months (Jan-Jun 2013)
future_dates = pd.date_range("2013-01-01", periods=6, freq="MS")

# Seasonal Naive future forecast (Jan-Jun 2013 = Jan-Jun 2012)
fc_snaive = y_all[12:18]
snaive_resid_std = np.std(y_all[12:] - y_all[:12], ddof=1)

# Holt-Winters future forecast + 95% forecast range
hw_full_fit = fit_holt_winters(y_all)
fc_hw = hw_full_fit.forecast(6)
hw_resid_std = np.std(y_all - hw_full_fit.fittedvalues, ddof=1)
horizons = np.arange(1, 7)
hw_margin = 1.96 * hw_resid_std * np.sqrt(horizons)

future_df = pd.DataFrame(
    {
        "date": future_dates,
        "Month": future_dates.strftime("%Y-%m"),
        "Seasonal_Naive": fc_snaive,
        "Holt_Winters": fc_hw,
        "Lower_95": np.clip(fc_hw - hw_margin, 0, None),
        "Upper_95": fc_hw + hw_margin,
        "WhatIf_Plus10pct": fc_hw * 1.10,
    }
)

# Compare with the retained Colab output before updating either file.
print(ts_val_table)
print(future_df.round(0))
for fitted in [hw_val_fit, hw_full_fit]:
    if not fitted.mle_retvals["success"]:
        raise RuntimeError("Fit did not converge. Keep the reference CSV.")
check = future_df.drop(columns=["date", "Month"]).to_numpy().round()
reference = np.array(
    [
        [96744, 125359, 101655, 149063, 137895],
        [103137, 136145, 102622, 169667, 149759],
        [164875, 171213, 130156, 212270, 188335],
        [174224, 183415, 136007, 230824, 201757],
        [195865, 202070, 149066, 255074, 222277],
        [202830, 202323, 144260, 260386, 222555],
    ]
)
if not np.array_equal(check, reference) or not np.array_equal(
    ts_val_table.iloc[:, 1:].values, [[65575, 68056.1, 34.82], [21444.6, 29513, 14.60]]
):
    raise RuntimeError("Fit differs from Colab on this machine. Reference files unchanged.")
future_df.drop(columns="date").to_csv(DATA / "forecast.csv", index=False)
pd.DataFrame(
    {
        "Month": monthly_df.date.iloc[-6:].dt.strftime("%Y-%m").to_numpy(),
        "Observed": y_ts_val,
        "Seasonal_Naive": val_pred_snaive,
        "Holt_Winters": val_pred_hw,
    }
).to_csv(DATA / "validation.csv", index=False)
