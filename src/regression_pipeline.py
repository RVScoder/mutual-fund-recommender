
import pandas as pd

from models.regression import (
    train_regression_model,
    predict_future_returns
)

from config import (
    REGRESSION_FEATURES,
    REGRESSION_TARGET,
    MODEL_READY_DATA_DIR
)


# Prepare regression dataset
def prepare_regression_data(data):

    required_columns = (
        ["scheme_code", "year"] +
        REGRESSION_FEATURES +
        [REGRESSION_TARGET]
    )

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing regression columns: {missing_columns}"
        )

    data = data.dropna(
        subset=required_columns
    ).copy()

    return data.reset_index(drop=True)


# Run regression training pipeline
def run_regression_pipeline(data):

    rf_data = prepare_regression_data(data)

    model, results, predictions, test_data = (
        train_regression_model(rf_data)
    )

    print("Regression training completed.")
    print("\nModel evaluation:")
    print(results.round(4).to_string(index=False))

    return model, results, predictions, test_data


# Predict future returns
def generate_predictions(data, model=None):

    data = data.copy()

    data["predicted_return_1y"] = predict_future_returns(
        data,
        model
    )

    return data
