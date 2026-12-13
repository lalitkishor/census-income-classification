"""Unit tests for data processing and the trained model utilities."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    train_model,
)


def _sample_training_data():
    return pd.DataFrame(
        {
            "age": [22, 25, 31, 45, 52, 58],
            "workclass": [
                "Private", "Private", "State-gov", "Private",
                "Self-emp", "Self-emp",
            ],
            "salary": [
                "<=50K", "<=50K", "<=50K", ">50K", ">50K", ">50K"
            ],
        }
    )


def test_process_data_encodes_categories_and_labels():
    data = _sample_training_data()
    features, labels, encoder, label_binarizer = process_data(
        data,
        categorical_features=["workclass"],
        label="salary",
        training=True,
    )

    assert isinstance(features, np.ndarray)
    assert features.shape[0] == len(data)
    assert labels.shape == (len(data),)
    assert encoder is not None
    assert label_binarizer is not None


def test_train_model_returns_fitted_random_forest():
    data = _sample_training_data()
    features, labels, _, _ = process_data(
        data,
        categorical_features=["workclass"],
        label="salary",
        training=True,
    )

    model = train_model(features, labels)

    assert isinstance(model, RandomForestClassifier)
    assert model.predict(features).shape == labels.shape


def test_inference_returns_binary_predictions():
    data = _sample_training_data()
    features, labels, _, _ = process_data(
        data,
        categorical_features=["workclass"],
        label="salary",
        training=True,
    )
    model = train_model(features, labels)

    predictions = inference(model, features)

    assert isinstance(predictions, np.ndarray)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_compute_model_metrics_returns_three_floats():
    precision, recall, f1 = compute_model_metrics(
        np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    )

    assert all(isinstance(value, float) for value in (precision, recall, f1))
    assert precision == 2 / 3
    assert recall == 1.0
    assert round(f1, 6) == round(0.8, 6)
