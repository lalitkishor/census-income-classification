"""Send a POST request to a deployed Census API and print its result."""

import argparse
import os

import requests

DEFAULT_PAYLOAD = {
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


def main():
    """Call the configured live API URL."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url",
        default=os.getenv("API_URL"),
        help="Deployed API root URL, or set the API_URL environment variable.",
    )
    args = parser.parse_args()
    if not args.url:
        parser.error(
            "Provide --url https://your-service.onrender.com or set API_URL."
        )

    endpoint = args.url.rstrip("/") + "/predict"
    response = requests.post(endpoint, json=DEFAULT_PAYLOAD, timeout=30)
    print("HTTP status code:", response.status_code)
    try:
        print("Inference result:", response.json())
    except requests.exceptions.JSONDecodeError:
        print("Response body:", response.text)
    response.raise_for_status()


if __name__ == "__main__":
    main()
