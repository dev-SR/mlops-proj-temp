# Online Shoppers Purchasing Intention — MLOps Project

**Student:** Sharukh Rahman · **Neptun:** L6HXIR

Binary classification on the [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online%20shoppers%20purchasing%20intention%20dataset) dataset (CC BY 4.0). A random sample of 4,000 rows (seed 42) predicts whether a session yields `Revenue`.

## What this project implements

The raw CSV is versioned with DVC. Preprocessing and training build a classifier for `Revenue`. A new model is promoted only when validation F1 meets the configured minimum, so a weaker model does not replace the current one.

| Component | What was achieved |
|-----------|-------------------|
| **MLflow** | Experiment tracking, model registry, and artifacts for train and predict |
| **REST API** | Tested `train` and `predict` endpoints; requests and predictions are logged for Evidently |
| **Docker Compose** | The full system starts with one `docker compose up --build` |
| **Evidently and Streamlit** | Streamlit shows an Evidently drift report from the prediction log |
| **Git and checks** | Public GitHub repo, pre-commit hooks, GitHub Actions for tests, coverage of at least 95%, and the Docker image. PEP 8 (Flake8, line length 120), type hints, and exact pins in `requirements.txt`. Business logic is in `src/` |
| **Airflow (extra, +5%)** | DAGs `shoppers_retrain` and `shoppers_drift` |
| **Pyright (extra, +5%)** | Mild-strict mode in `pyproject.toml`, applied to `src/` |
| **Feature branches (extra, +2%)** | History kept, including `feat/mlflow-registry`, `feat/fastapi-train-predict`, `feat/docker-compose-full`, `feat/airflow-dag` |
| **Merge into main (extra, +2%)** | Those feature branches were merged into `main` |
| **Demo (extra, +5%)** | `docker compose up --build`, then Swagger, MLflow, Streamlit, and Airflow |

## Quick start

```bash
cp .env.example .env
mkdir -p secrets && cp secrets_example/* secrets/
# Ensure raw data exists (DVC pull, or):
cp tests/fixtures/shoppers.csv data/raw/shoppers.csv

docker compose up --build
```

| Service | URL |
|---------|-----|
| FastAPI / Swagger | http://localhost:8000/docs |
| MLflow | http://localhost:5500 |
| Streamlit (Evidently) | http://localhost:8501 |
| Airflow | http://localhost:8080 (airflow / airflow) |
| MinIO console | http://localhost:9001 |

**UIs stay empty until you generate data.** Order:

1. `POST /train` (Swagger) — fills MLflow + `models/`
2. `POST /predict` — fills `logs/predictions.jsonl` (needed for Evidently)
3. Streamlit → Generate report, or `POST /drift` (auto-seeds predicts if log empty)
4. Airflow → unpause + trigger `shoppers_retrain` / `shoppers_drift` (DAGs call the API)

Full requirement matrix: [`docs/REQUIREMENTS_CHECKLIST.md`](docs/REQUIREMENTS_CHECKLIST.md).

Submission docs:

| Doc | Path |
|-----|------|
| One-page submission PDF | [`docs/L6HXIR_submission.pdf`](docs/L6HXIR_submission.pdf) |
| One-pager source | [`docs/submission_one_pager.md`](docs/submission_one_pager.md) |
| Live demo notes | [`docs/DEMO.md`](docs/DEMO.md) |

### Example API calls

```bash
# Train (prepare + train + evaluate)
curl -X POST http://localhost:8000/train

# Predict (creates prediction log for Evidently)
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"instances":[{"Administrative":1,"Administrative_Duration":10.0,"Informational":0,"Informational_Duration":0.0,"ProductRelated":20,"ProductRelated_Duration":200.0,"BounceRates":0.01,"ExitRates":0.02,"PageValues":5.0,"SpecialDay":0.0,"Month":"Nov","OperatingSystems":1,"Browser":1,"Region":1,"TrafficType":1,"VisitorType":"Returning_Visitor","Weekend":false}]}'

# Drift report (seeds sample predicts if log still empty)
curl -X POST 'http://localhost:8000/drift?seed_if_empty=true'
```

## Local development (without Compose)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements_dev.txt
export MLFLOW_TRACKING_URI=file://$PWD/mlruns
export MLFLOW_HOST_TRACKING_URI=file://$PWD/mlruns
export MLFLOW_REGISTERED_MODEL=""

cp tests/fixtures/shoppers.csv data/raw/shoppers.csv
python -m src.shoppers.prepare
python -m src.shoppers.train
python -m src.shoppers.evaluate

uvicorn src.shoppers.api:app --reload --port 8000
```

### Quality gates

```bash
flake8 src tests app --count
pyright src
pytest -v
coverage run -m pytest && coverage report -m --fail-under=95
```

### DVC

```bash
dvc repro          # prepare → train → evaluate
dvc metrics show
dvc dag
```

## Project layout

```
src/shoppers/     # business logic (prepare, train, evaluate, scoring, api, drift)
app/              # thin Streamlit UI
airflow/dags/     # thin Airflow DAGs
tests/shoppers/   # unit + API tests (count toward coverage)
screenshots/      # required demo screenshots
data/raw/         # DVC-tracked CSV
```

## Screenshots

Captured from the running stack (2026-11-28):

| File | Content |
|------|---------|
| `screenshots/mlflow_dashboard.png` | MLflow runs (`shoppers` v1–v3) |
| `screenshots/mlflow2.png` | MLflow metric charts |
| `screenshots/api_swagger.png` | Swagger train/predict |
| `screenshots/docker.png` | Docker Desktop container list |
| `screenshots/minio.png` | MinIO `mlflow` bucket |
| `screenshots/streamlit_evidently.png` | Streamlit with Evidently report |
| `screenshots/aiflow2.png` | Airflow DAG list (`shoppers_drift`, `shoppers_retrain`) |
| `screenshots/airflow1.png` | Airflow `shoppers_drift` run detail |

## AI usage

Cursor / Composer was used to scaffold the project from the course lab examples (`github-ml-tests`, `github-docker-mlflow`), adapt the churn pipeline to the shoppers dataset, add FastAPI / Evidently / Streamlit / Airflow layers, and generate tests to meet the 95% coverage and mild-strict Pyright gates. All generated code was reviewed and adapted to the assignment constraints.

## Bonuses implemented

- Airflow (+5%): DAGs `shoppers_retrain` and `shoppers_drift` call the API.
- Pyright mild-strict mode (+5%): the course configuration in `pyproject.toml`, applied to `src/`.
- Feature branches with preserved history (+2%): `feat/mlflow-registry`, `feat/fastapi-train-predict`, `feat/docker-compose-full`, `feat/airflow-dag`, and others.
- Main only via merge commits / PRs (+2%): those feature branches were merged into `main`.
- Demo-ready stack (compose up walkthrough) (+5%): `docker compose up --build`, then Swagger, MLflow, Streamlit, and Airflow. Notes are in `docs/DEMO.md`.

## Licence / data

Dataset licence: **CC BY 4.0** (UCI). Code in this repository is for the DEIRF MLOps semester project.
