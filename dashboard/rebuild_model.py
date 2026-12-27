"""Refit the notebook's selected E10 pipeline with the saved Optuna settings."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from pipeline import BASE_FEATURES, build_preprocessor

DATA = Path(__file__).resolve().parent / "data"
PARAMS = {
    "n_estimators": 273,
    "learning_rate": 0.04954478486295863,
    "max_depth": 5,
    "min_samples_leaf": 9,
    "subsample": 0.7554563366576581,
    "random_state": 42,
}


def train():
    df = pd.read_csv(DATA / "hour.csv").sort_values(["dteday", "hr"])
    dates = df.dteday.unique()
    earlier = df.dteday.isin(dates[: int(0.80 * len(dates))])
    train, test = df.loc[earlier], df.loc[~earlier].copy()
    assert (len(train), len(test)) == (13891, 3488)
    model = Pipeline(
        [("prep", build_preprocessor(add_cyclical=True)), ("model", GradientBoostingRegressor(**PARAMS))]
    )
    model.fit(train[BASE_FEATURES], train.cnt)
    test["predicted"] = np.clip(model.predict(test[BASE_FEATURES]), 0, None)
    y, p = test.cnt, test.predicted
    scores = (
        round(mean_absolute_error(y, p), 2),
        round(root_mean_squared_error(y, p), 2),
        round(r2_score(y, p), 4),
    )
    print("Held-out MAE, RMSE and R²", scores)
    if scores != (48.91, 72.64, 0.8915):
        raise RuntimeError("Model differs from Colab. Check versions before replacing the reference.")
    test[["instant", "predicted"]].to_csv(DATA / "test_predictions.csv", index=False)
    joblib.dump(model, DATA / "e10.joblib", compress=3)


if __name__ == "__main__":
    train()
