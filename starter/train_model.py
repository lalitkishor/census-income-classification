"""Train the Census classifier and report performance on categorical slices."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    save_model,
    train_model,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "census.csv"
MODEL_PATH = PROJECT_ROOT / "model"
SLICE_OUTPUT_PATH = PROJECT_ROOT / "slice_output.txt"

CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
LABEL = "salary"


def evaluate_slices(model, test_data, encoder, lb):
    """Compute precision, recall, and F1 for every categorical value."""
    rows = []
    for feature in CATEGORICAL_FEATURES:
        for value in sorted(test_data[feature].dropna().unique()):
            subset = test_data.loc[test_data[feature] == value]
            X_slice, y_slice, _, _ = process_data(
                subset,
                categorical_features=CATEGORICAL_FEATURES,
                label=LABEL,
                training=False,
                encoder=encoder,
                lb=lb,
            )
            predictions = inference(model, X_slice)
            precision, recall, f1 = compute_model_metrics(
                y_slice, predictions
            )
            rows.append(
                {
                    "feature": feature,
                    "value": value,
                    "count": len(subset),
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )
    return rows


def main() -> None:
    """Load data, train and save artifacts, and write slice metrics."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Census dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    train, test = train_test_split(
        data,
        test_size=0.20,
        random_state=42,
        stratify=data[LABEL],
    )

    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=CATEGORICAL_FEATURES,
        label=LABEL,
        training=True,
    )
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=CATEGORICAL_FEATURES,
        label=LABEL,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    model = train_model(X_train, y_train)
    predictions = inference(model, X_test)
    precision, recall, f1 = compute_model_metrics(y_test, predictions)
    save_model(model, encoder, lb, MODEL_PATH)

    slice_rows = evaluate_slices(model, test, encoder, lb)
    with SLICE_OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        output_file.write(
            "feature,value,count,precision,recall,f1\n"
        )
        for row in slice_rows:
            output_file.write(
                f"{row['feature']},{row['value']},{row['count']},"
                f"{row['precision']:.4f},{row['recall']:.4f},"
                f"{row['f1']:.4f}\n"
            )

    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"Saved model and preprocessing artifacts to: {MODEL_PATH}")
    print(f"Saved {len(slice_rows)} slice results to: {SLICE_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
