# Live demo guide (+5%) — L6HXIR

Use with `docs/L6HXIR_demo_presentation.pptx` (or `L6HXIR_demo_slides.pdf`).

## Before you start (~5 min)

```bash
cp .env.example .env   # if needed
mkdir -p secrets && cp secrets_example/* secrets/
cp tests/fixtures/shoppers.csv data/raw/shoppers.csv   # or dvc pull
docker compose up --build
```

Wait until API health is OK: `curl -s http://localhost:8000/health`

| Service | URL |
|---------|-----|
| Swagger | http://localhost:8000/docs |
| MLflow | http://localhost:5500 |
| Streamlit | http://localhost:8501 |
| Airflow | http://localhost:8080 (`airflow` / `airflow`) |

## Script (≈8–10 minutes)

1. **Slide: Problem** — Revenue classification; UCI licence; 4k sample.
2. **Slide: Architecture** — point at Compose services; logic in `src/shoppers/`.
3. **Live:** Swagger → `POST /train` → show `metrics`, `run_id`, `model_path`.
4. **Live:** `POST /predict` with one instance → show response + mention `logs/predictions.jsonl`.
5. **Live:** MLflow → experiment run (params/metrics/artifacts) + registered model / Staging if gate passed.
6. **Live:** Streamlit → Generate report (or `POST /drift`) → show Evidently HTML.
7. **Live:** Airflow → unpause `shoppers_retrain` / `shoppers_drift` → trigger one DAG → success in logs.
8. **Slide: Quality** — coverage ≥95%, CI, DVC, bonuses.
9. **Q&A**

## Capture screenshots after demo

Save under `screenshots/` (replace placeholders):

- `mlflow_dashboard.png`
- `api_swagger.png`
- `docker_ps.png` (`docker compose ps`)
- `streamlit_evidently.png`
- `airflow_dashboard.png`

## If something looks empty

Always **train → predict → drift** in that order. `/drift?seed_if_empty=true` seeds stratified validation rows if the prediction log is missing.
