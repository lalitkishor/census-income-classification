"""Endpoint tests for the FastAPI application."""

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

LOW_INCOME_EXAMPLE = {
    "age": 25,
    "workclass": "Private",
    "fnlgt": 226802,
    "education": "11th",
    "education-num": 7,
    "marital-status": "Never-married",
    "occupation": "Machine-op-inspct",
    "relationship": "Own-child",
    "race": "Black",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

HIGH_INCOME_EXAMPLE = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 287927,
    "education": "Masters",
    "education-num": 14,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 60,
    "native-country": "United-States",
}


def test_get_root_endpoint_returns_welcome_message():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to the Census Income Prediction API."
    }


def test_post_predict_returns_low_income_class():
    response = client.post("/predict", json=LOW_INCOME_EXAMPLE)

    assert response.status_code == 200
    assert response.json() == {"prediction": "<=50K"}


def test_post_predict_returns_high_income_class():
    response = client.post("/predict", json=HIGH_INCOME_EXAMPLE)

    assert response.status_code == 200
    assert response.json() == {"prediction": ">50K"}
