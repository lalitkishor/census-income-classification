"""Model training, evaluation, inference, and artifact persistence."""

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score


def train_model(X_train, y_train):
    """Train and return a deterministic random forest classifier."""
    model = RandomForestClassifier(
        n_estimators=160,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """Return precision, recall, and F1 for the positive class."""
    fbeta = fbeta_score(y, preds, beta=1, zero_division=0)
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    return float(precision), float(recall), float(fbeta)


def inference(model, X):
    """Return class predictions for the provided processed features."""
    return model.predict(X)


def save_model(model, encoder, lb, output_dir="model"):
    """Persist model and fitted preprocessing artifacts for later inference."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path / "model.pkl")
    if encoder is not None:
        joblib.dump(encoder, output_path / "encoder.pkl")
    if lb is not None:
        joblib.dump(lb, output_path / "lb.pkl")


def load_model(input_dir="model"):
    """Load model and fitted preprocessing artifacts from disk."""
    input_path = Path(input_dir)
    required_files = [
        input_path / "model.pkl",
        input_path / "encoder.pkl",
        input_path / "lb.pkl",
    ]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required model artifacts are missing: " + ", ".join(missing)
            + ". Run `python -m starter.train_model` from the project root."
        )
    return tuple(joblib.load(path) for path in required_files)
