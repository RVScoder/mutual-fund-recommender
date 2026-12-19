
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from config import (
    REGRESSION_FEATURES,
    REGRESSION_TARGET,
    RANDOM_FOREST_PARAMS,
    RANDOM_FOREST_MODEL_PATH,
    TRAIN_END_YEAR,
    TEST_START_YEAR,
    TEST_END_YEAR
)


def train_regression_model(data):

    train = data[data["year"] <= TRAIN_END_YEAR].copy()

    test = data[
        data["year"].between(TEST_START_YEAR, TEST_END_YEAR)
    ].copy()

    if train.empty or test.empty:
        raise ValueError("Training or testing dataset is empty.")

    X_train = train[REGRESSION_FEATURES]
    y_train = train[REGRESSION_TARGET]

    X_test = test[REGRESSION_FEATURES]
    y_test = test[REGRESSION_TARGET]

    model = RandomForestRegressor(**RANDOM_FOREST_PARAMS)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mean_predictions = np.full(len(y_test), y_train.mean())
    momentum_predictions = X_test["return_1y"].values

    results = pd.DataFrame([
        evaluate_model("Training Mean Baseline", y_test, mean_predictions),
        evaluate_model("Historical Momentum", y_test, momentum_predictions),
        evaluate_model("Random Forest", y_test, predictions)
    ])

    RANDOM_FOREST_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, RANDOM_FOREST_MODEL_PATH)

    predictions = pd.Series(
        predictions,
        index=test.index,
        name="predicted_return_1y"
    )

    return model, results, predictions, test


def evaluate_model(name, actual, predicted):

    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


def load_regression_model():

    return joblib.load(RANDOM_FOREST_MODEL_PATH)


def predict_future_returns(data, model=None):

    if model is None:
        model = load_regression_model()

    X = data[REGRESSION_FEATURES]

    predictions = model.predict(X)

    return pd.Series(
        predictions,
        index=data.index,
        name="predicted_return_1y"
    )
