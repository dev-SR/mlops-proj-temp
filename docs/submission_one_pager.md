# Semester project submission

**Name:** Sharukh Rahman · **Neptun:** L6HXIR · **Date:** 2026-11-28

**Repository:** [https://github.com/dev-SR/mlops-proj-temp](https://github.com/dev-SR/mlops-proj-temp) (public)

This project uses a random sample of 4,000 rows (seed 42) from the UCI Online Shoppers Purchasing Intention dataset (CC BY 4.0). The task is binary classification of the target `Revenue`. This ZIP contains the preprocessed files `train.csv` and `valid.csv`.

## Implementation

**Data and model.** The raw dataset is versioned with DVC. The project preprocesses the data and trains a classifier for `Revenue`. Metric values themselves are not the aim. A newly trained model is promoted only when its validation F1 reaches the configured minimum, which stops a weaker model from replacing the current one.

**MLflow.** Training runs are tracked, including parameters, metrics, and the training data. The model is entered in the model registry. Artifacts are saved for both the train and the predict steps. Tracking and the registry run on Postgres, with files stored in MinIO.

**REST API.** The pipeline is published as tested `train` and `predict` endpoints. Each request and each prediction is logged, and that log is the input of the Evidently drift report.

**Docker Compose.** The full system starts with one command, `docker compose up --build`.

**Evidently and Streamlit.** Streamlit presents an Evidently drift report built from the logged predictions.

**Git and quality checks.** The code is in a public GitHub repository (63 commits). Pre-commit hooks and GitHub Actions run the tests, check coverage (at least 95%, including the test code), and build the Docker image. The Python code follows PEP 8 (Flake8, line length 120) and is type-hinted. `requirements.txt` pins exact versions. Business logic is in `src/`; Streamlit and Airflow only call that code. The README documents how to start and use the system.

## Bonuses implemented

- **Airflow (+5%).** DAGs `shoppers_retrain` and `shoppers_drift` call the API.
- **Pyright mild-strict mode (+5%).** The course configuration in `pyproject.toml` is applied to `src/`.
- **Feature branches with preserved history (+2%).** Includes `feat/mlflow-registry`, `feat/fastapi-train-predict`, `feat/docker-compose-full`, and `feat/airflow-dag`.
- **Main only via merge commits / PRs (+2%).** Those feature branches were merged into `main`.
- **Demo-ready stack (+5%).** One `docker compose up --build`, then the Swagger, MLflow, Streamlit, and Airflow walkthrough.

## AI assistance

Cursor was used as a development assistant for troubleshooting, exploring implementation approaches (MLflow, FastAPI, and Docker Compose), and improving test coverage and documentation. All code integration, implementation decisions, testing, and final verification were carried out by me.

## Screenshots

Captured on 2026-11-28 and stored in `screenshots/`. MLflow dashboard: `mlflow_dashboard.png`, `mlflow2.png`. REST API: `api_swagger.png`. Docker: `docker.png`. Streamlit with Evidently: `streamlit_evidently.png`. Airflow: `aiflow2.png`, `airflow1.png`.
