"""FastAPI application for Census income prediction."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.model import inference, load_model
from starter.ml.data import process_data

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "model"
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

CENSUS_EXAMPLE = {
    "age": 39,
    "workclass": "State-gov",
    "fnlgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


class CensusInput(BaseModel):
    """Validated representation of one Census observation."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        json_schema_extra={"examples": [CENSUS_EXAMPLE]},
    )

    age: int = Field(description="Age in years", examples=[39])
    workclass: str = Field(examples=["State-gov"])
    fnlgt: int = Field(
        description="Census final sampling weight", examples=[77516]
    )
    education: str = Field(examples=["Bachelors"])
    education_num: int = Field(alias="education-num", examples=[13])
    marital_status: str = Field(
        alias="marital-status", examples=["Never-married"]
    )
    occupation: str = Field(examples=["Adm-clerical"])
    relationship: str = Field(examples=["Not-in-family"])
    race: str = Field(examples=["White"])
    sex: str = Field(examples=["Male"])
    capital_gain: int = Field(alias="capital-gain", examples=[2174])
    capital_loss: int = Field(alias="capital-loss", examples=[0])
    hours_per_week: int = Field(alias="hours-per-week", examples=[40])
    native_country: str = Field(
        alias="native-country", examples=["United-States"]
    )


class PredictionResponse(BaseModel):
    """Response returned by the inference endpoint."""

    prediction: Literal["<=50K", ">50K"]


app = FastAPI(
    title="Census Income Prediction API",
    description=(
        "Predicts whether Census income is <=50K or >50K using a trained "
        "classification model."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_artifacts() -> tuple[Any, Any, Any]:
    """Load model and preprocessing artifacts once per application process."""
    return load_model(MODEL_PATH)


@app.get("/")
def read_root() -> dict[str, str]:
    """Return a welcome message at the API root."""
    return {"message": "Welcome to the Census Income Prediction API."}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: CensusInput) -> PredictionResponse:
    """Predict the income class for one Census record."""
    model, encoder, lb = get_artifacts()
    row = pd.DataFrame([data.model_dump(by_alias=True)])
    features, _, _, _ = process_data(
        row,
        categorical_features=CATEGORICAL_FEATURES,
        training=False,
        encoder=encoder,
        lb=lb,
    )
    predicted_class = inference(model, features)
    label = lb.inverse_transform(predicted_class.reshape(-1, 1))[0]
    return PredictionResponse(prediction=str(label))
