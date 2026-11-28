# Semester project submission — L6HXIR

| Field | Value |
|-------|--------|
| **Name** | Sharukh Rahman |
| **Neptun** | L6HXIR |
| **Date** | 2026-11-28 |
| **Course** | DEIRF MLOps semester project |

## Git repository

- **URL:** https://github.com/dev-SR/mlops-proj-temp
- Please grant read access to **github@deirf.hu** if the repository is private.
- Dataset: UCI Online Shoppers Purchasing Intention (CC BY 4.0), 4 000-row random sample (seed 42).

## Screenshot locations (in repository)

| Evidence | Path |
|----------|------|
| MLflow dashboard | `screenshots/mlflow_dashboard.png` |
| REST API (Swagger train/predict) | `screenshots/api_swagger.png` |
| Docker Compose running | `screenshots/docker_ps.png` |
| Streamlit + Evidently drift | `screenshots/streamlit_evidently.png` |
| Airflow DAGs | `screenshots/airflow_dashboard.png` |

## Remarks / technical notes

- Stack starts with a single `docker compose up --build` (API, MLflow, Streamlit, Airflow, Postgres, MinIO).
- Bonuses: Airflow, Pyright mild-strict, feature branches + merge-only main, live demo outline in `docs/DEMO.md`.
- Coverage gate >=95% (`coverage report --fail-under=95`); CI in `.github/workflows/ci.yaml`.
- **Known ops notes (resolved in code):** Airflow DAGs call FastAPI over HTTP (thin wrappers); shared Airflow `secret_key`; MLflow `--allowed-hosts "*"` for Compose DNS; `/drift` can seed stratified predicts if the log is empty.
- **Before Moodle ZIP:** replace placeholder PNGs with live captures after `docker compose up` -> `/train` -> `/predict` -> Streamlit/Airflow. Preprocessed CSVs: `data/processed/train.csv`, `data/processed/valid.csv`.
- AI usage: briefly described in `README.md` (Cursor/Composer for scaffolding + tests; reviewed by author).
