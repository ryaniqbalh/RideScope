"""Dashboard data contracts. Only the history view is affected by history filters."""

import calendar
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEASONS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Autumn"}
WEATHER = {1: "Clear / partly cloudy", 2: "Mist / cloudy", 3: "Light rain / snow", 4: "Severe weather"}
DAY_TYPES = {1: "Working day", 0: "Weekend / holiday"}
DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
MONTHS = list(calendar.month_name)
# Reference months & calendar assumptions from the team's Step 4 function.
REF_MONTH = {1: 3, 2: 6, 3: 9, 4: 12}
COMMUTE = [7, 8, 9, 17, 18, 19]


def history():
    frame = pd.read_csv(DATA / "hour.csv", parse_dates=["dteday"])
    if (
        len(frame) != 17379
        or frame.duplicated(["dteday", "hr"]).any()
        or not (frame["cnt"] == frame["casual"] + frame["registered"]).all()
    ):
        raise ValueError("The bundled hourly data failed its integrity checks.")
    frame["period"] = frame.dteday.dt.to_period("M").dt.to_timestamp()
    frame["year"] = frame.dteday.dt.year
    return frame.sort_values(["dteday", "hr"]).reset_index(drop=True)


def subset(frame, year=None, month=None, season=None, day_type=None):
    for column, value in [("year", year), ("mnth", month), ("season", season), ("workingday", day_type)]:
        if value is not None:
            frame = frame.loc[frame[column] == value]
    return frame


def read_model():
    # Load only this locally generated, fixed-path asset, never an upload.
    return joblib.load(DATA / "e10.joblib")


def scenario_rows(
    season,
    working,
    weather,
    temp,
    humidity=0.60,
    wind=0.18,
    feels=None,
    year=2012,
    month=None,
    weekday=None,
    holiday=False,
):
    from pipeline import BASE_FEATURES

    if month is None:
        month = REF_MONTH[season]
    if weekday is None:
        weekday = 3 if working or holiday else 6
    if working != int(weekday not in [0, 6] and not holiday):
        raise ValueError("Inconsistent weekday / workday selection.")
    return pd.DataFrame(
        {
            "season": season,
            "yr": year - 2011,
            "mnth": month,
            "hr": np.arange(24),
            "holiday": int(holiday),
            "weekday": weekday,
            "workingday": int(working),
            "weathersit": weather,
            "temp": temp,
            "atemp": temp if feels is None else feels,
            "hum": humidity,
            "windspeed": wind,
        }
    )[BASE_FEATURES]


def predict(model, features):
    return np.maximum(model.predict(features), 0.0)


def projections(growth=False):
    frame = pd.read_csv(DATA / "forecast.csv", parse_dates=["Month"])
    frame["active"] = frame["WhatIf_Plus10pct"] if growth else frame["Holt_Winters"]
    frame["lower"] = frame.Lower_95 * (1.10 if growth else 1.0)
    frame["upper"] = frame.Upper_95 * (1.10 if growth else 1.0)
    return frame


def validation():
    return pd.read_csv(DATA / "validation.csv", parse_dates=["Month"])


def measure(actual, estimates):
    y, p = np.asarray(actual), np.asarray(estimates)
    e = p - y
    return {
        "MAE": np.abs(e).mean(),
        "RMSE": np.sqrt(np.mean(e**2)),
        "R2": 1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2) if np.ptp(y) > 0 else np.nan,
        "MAPE": np.mean(np.abs(e / y)) * 100 if np.all(y > 0) else np.nan,
        "Bias": e.mean(),
    }


def test_results(frame):
    test = frame.merge(
        pd.read_csv(DATA / "test_predictions.csv"), on="instant", how="inner", validate="1:1"
    )
    test["Period"] = np.where(
        test.workingday.eq(1) & test.hr.isin(COMMUTE), "Commuting peak", "Other hours"
    )
    test["Weather"] = test.weathersit.map(WEATHER)
    test["Season"] = test.season.map(SEASONS)
    test["Day type"] = test.workingday.map(DAY_TYPES)
    return test
