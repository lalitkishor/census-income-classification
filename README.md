# Census Income Classification API


GitHub URL :- https://github.com/lalitkishor/census-income-classification/action
Web URL:- https://census-income-classification.onrender.com/docs
This repository trains a binary classifier on the UCI Adult Census Income
dataset, evaluates its performance on a held-out test set and categorical
data slices, exposes model inference through FastAPI, and runs tests and lint
checks in GitHub Actions.

## Project layout

- `data/census.csv`: cleaned Census dataset; original feature names are retained.
- `starter/ml/data.py`: categorical encoding and label preprocessing.
- `starter/ml/model.py`: model training, inference, metrics, and artifact loading.
- `starter/train_model.py`: reproducible training and slice evaluation script.
- `model/`: trained model and fitted preprocessing artifacts.
- `main.py`: FastAPI root and `/predict` endpoints.
- `tests/`: model and API tests.
- `scripts/query_api.py`: POST request to a deployed API.
- `.github/workflows/ci-cd.yml`: GitHub Actions CI and optional Render deployment.
- `render.yaml`: Render service configuration.

## Environment and installation

Development and CI use Python 3.13.5. From the repository root, create and
activate a virtual environment, then install the dependencies and package:

```bash
python3.13 -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Train the model

The final model and all fitted preprocessing objects are already included in
`model/`, so reviewers can run inference without training. To reproduce the
training run and regenerate `slice_output.txt`, execute:

```bash
python -m starter.train_model
```

The training script uses an 80/20 stratified train-test split with a fixed
random seed. It writes `model/model.pkl`, `model/encoder.pkl`, and `model/lb.pkl`,
and evaluates all observed values of the categorical features listed in the
script. Slice metrics are written to `slice_output.txt`.

## Tests and lint

```bash
pytest -q
flake8 main.py starter tests scripts
python sanitycheck.py
```

When running the sanity checker, enter `tests/test_api.py` at its prompt. The
project includes at least six tests, including separate API tests for each
possible prediction.

## Run the API locally

```bash
uvicorn main:app --reload
```

The root endpoint is `GET /`. Model inference is available at `POST /predict`.
Interactive request documentation, including a sample request body, is at
`/docs`.

Example request body (field names containing hyphens are kept as in the CSV):

```json
{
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
  "native-country": "United-States"
}
```

## GitHub repository

Create your own GitHub repository for the finished project and add its URL to this section before submission. The archive initially contains the starter repository remote, not a personal submission repository. After creating your repository, update the remote with `git remote set-url origin https://github.com/YOUR-ACCOUNT/YOUR-REPOSITORY.git` and verify it with `git remote -v`.

Personal GitHub repository URL: **add your repository URL here**.

## GitHub Actions and deployment

The workflow in `.github/workflows/ci-cd.yml` runs `pytest` and `flake8` on pushes
to `main` or `master` and on pull requests targeting those branches. Protect
the chosen default branch in GitHub and require the test job to pass before
merging. For deployment, create a Render web service from this repository and
add its deploy-hook URL as the GitHub Actions repository secret
`RENDER_DEPLOY_HOOK_URL`. The deployment job runs only after the CI job succeeds
and only on pushes to `main` or `master`. The secret is read from GitHub Actions
and is not stored in the repository. `render.yaml` disables provider-side
auto-deploy so that deployment is triggered by the successful workflow.

The deployment configuration uses the repository root, installs
`requirements.txt`, and starts the app with Uvicorn. The included Render Blueprint selects the Free web-service plan and turns
provider-side auto-deploy off so the tested GitHub Actions deployment job is
the only deployment trigger. Free Render web services spin down after 15
minutes without traffic and can take about a minute to wake; a paid plan can
remove these free-tier limits. Check current plan details before deployment.
Protect the deployment branch and keep deploy credentials in repository
secrets only.

After deployment, test the live root endpoint in a browser and run the live
POST script (replace the URL with the deployed service root):

```bash
python scripts/query_api.py --url https://YOUR-SERVICE.onrender.com
```

## Required submission evidence

The following screenshots must be captured from the actual running services or
workflow; do not create placeholder evidence:

- `screenshots/example.png`: Swagger UI showing the POST example request body.
- `screenshots/continuous_integration.png`: successful GitHub Actions test run.
- `screenshots/continuous_deployment.png`: successful deployment or enabled CD.
- `screenshots/live_get.png`: browser showing the live root GET response.
- `screenshots/live_post.png`: live POST script output with inference and HTTP status.

The starter `.gitignore` excludes generated model files and screenshots. Stage
only the required artifacts and screenshots explicitly, for example:

```bash
git add -f model/model.pkl model/encoder.pkl model/lb.pkl
# After capturing each required screenshot:
# git add -f screenshots/example.png
# git add -f screenshots/continuous_integration.png
# git add -f screenshots/continuous_deployment.png
# git add -f screenshots/live_get.png
# git add -f screenshots/live_post.png
git diff --cached --name-only
```

Do not commit access tokens, deploy-hook URLs, passwords, or other credentials.

