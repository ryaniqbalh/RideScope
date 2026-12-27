"""Group 8 notebook preprocessing, kept in an importable module for model loading."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_FEATURES = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]


class SensorCleanerAndFeatureMaker(BaseEstimator, TransformerMixin):
    """Row-wise sensor cleaner + optional cyclical & domain feature engineering."""

    def __init__(self, add_cyclical=False):
        self.add_cyclical = add_cyclical

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X.loc[X["hum"] == 0, "hum"] = np.nan
        X.loc[X["atemp"] == 0, "atemp"] = np.nan
        X["windspeed_is_zero"] = (X["windspeed"] == 0).astype(int)
        if self.add_cyclical:
            X["hr_sin"] = np.sin(2 * np.pi * X["hr"] / 24.0)
            X["hr_cos"] = np.cos(2 * np.pi * X["hr"] / 24.0)
            X["mnth_sin"] = np.sin(2 * np.pi * X["mnth"] / 12.0)
            X["mnth_cos"] = np.cos(2 * np.pi * X["mnth"] / 12.0)
            X["weekday_sin"] = np.sin(2 * np.pi * X["weekday"] / 7.0)
            X["weekday_cos"] = np.cos(2 * np.pi * X["weekday"] / 7.0)
            X["is_commute_peak"] = (
                (X["workingday"] == 1) & (X["hr"].isin([7, 8, 9, 17, 18, 19]))
            ).astype(int)
            X["temp_hum_interaction"] = X["temp"] * (1.0 - X["hum"].fillna(0.63))
        return X


def build_preprocessor(add_cyclical=False):
    cat_cols = ["season", "weathersit"]
    num_cols = [
        "yr",
        "mnth",
        "hr",
        "holiday",
        "weekday",
        "workingday",
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "windspeed_is_zero",
    ]
    if add_cyclical:
        num_cols += [
            "hr_sin",
            "hr_cos",
            "mnth_sin",
            "mnth_cos",
            "weekday_sin",
            "weekday_cos",
            "is_commute_peak",
            "temp_hum_interaction",
        ]

    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    col_tf = ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])
    return Pipeline(
        [("cleaner", SensorCleanerAndFeatureMaker(add_cyclical=add_cyclical)), ("col_tf", col_tf)]
    )
