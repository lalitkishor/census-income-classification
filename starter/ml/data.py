"""Data preprocessing utilities for the Census income classifier."""

import numpy as np
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder


def process_data(
    X,
    categorical_features=None,
    label=None,
    training=True,
    encoder=None,
    lb=None,
):
    """Encode categorical columns and optionally binarize the target label.

    Parameters
    ----------
    X : pandas.DataFrame
        Input features, optionally including the target column.
    categorical_features : list[str], optional
        Names of the categorical columns to one-hot encode.
    label : str, optional
        Target column name. If omitted, an empty target array is returned.
    training : bool, default=True
        Fit preprocessing objects when True; reuse fitted objects otherwise.
    encoder : sklearn.preprocessing.OneHotEncoder, optional
        Fitted categorical encoder required when ``training`` is False.
    lb : sklearn.preprocessing.LabelBinarizer, optional
        Fitted target binarizer required for labeled inference/evaluation.

    Returns
    -------
    tuple
        Processed feature matrix, target array, encoder, and label binarizer.
    """
    categorical_features = categorical_features or []
    X = X.copy()

    if label is not None:
        y = X.pop(label)
    else:
        y = np.array([])

    if categorical_features:
        categorical_values = X[categorical_features].astype(str).to_numpy()
    else:
        categorical_values = np.empty((len(X), 0))

    continuous_values = X.drop(
        columns=categorical_features
    ).to_numpy(dtype=np.float64)

    if training:
        if categorical_features:
            encoder = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False
            )
            categorical_values = encoder.fit_transform(categorical_values)
        if label is not None:
            lb = LabelBinarizer()
            y = lb.fit_transform(y.astype(str)).ravel()
    else:
        if categorical_features:
            if encoder is None:
                raise ValueError(
                    "A fitted encoder is required when training=False."
                )
            categorical_values = encoder.transform(categorical_values)
        if label is not None:
            if lb is None:
                raise ValueError(
                    "A fitted label binarizer is required for labeled data."
                )
            y = lb.transform(y.astype(str)).ravel()

    features = np.concatenate(
        [continuous_values, categorical_values], axis=1
    )
    return features, y, encoder, lb
