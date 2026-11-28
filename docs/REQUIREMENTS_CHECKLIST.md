# Semester project requirements checklist (L6HXIR)

Use this while demos / screenshots / Moodle packaging. Mark items when verified on a running stack.

## Core ML + MLOps

| # | Requirement | Where / how to verify | Status |
|---|-------------|------------------------|--------|
| 1 | Preprocess + train classification model (`Revenue`) | `POST /train` or `dvc repro` | [ ] |
| 2 | Auto improve / prevent degradation (`min_f1` gate + registry promotion) | `params.yaml` `evaluate.min_f1`; `evaluate.promote_model_if_passing` | [ ] |
| 3 | MLflow experiment tracking | http://localhost:5500 — runs with params/metrics | [ ] |
| 4 | MLflow model registry | Registered model `shoppers` after train | [ ] |
| 5 | REST `train` + `predict` endpoints | http://localhost:8000/docs | [ ] |
| 6 | Tests for API / pipeline | `pytest -v` | [ ] |
| 7 | Screenshot of API test (Swagger/Postman/Python) | `screenshots/api_swagger.png` | [x] |
| 8 | MLflow artifacts for **train** and **predict** | Artifacts on train run + predict batch JSON | [ ] |
| 9 | Log requests + predictions for Evidently | `logs/predictions.jsonl` after `POST /predict` | [ ] |

## Tooling stack

| # | Requirement | Where / how | Status |
|---|-------------|-------------|--------|
| 10 | Git repository | Public: https://github.com/dev-SR/mlops-proj-temp | [x] |
| 11 | DVC for dataset | `data/raw/shoppers.csv.dvc` | [ ] |
| 12 | GitHub Actions: tests | `.github/workflows/ci.yaml` | [ ] |
| 13 | GitHub Actions: coverage ≥95% | CI `coverage report --fail-under=95` | [ ] |
| 14 | GitHub Actions: Docker image build | CI `build-and-push` on main | [ ] |
| 15 | Pre-commit hooks | `.pre-commit-config.yaml` | [ ] |
| 16 | Docker + Compose | `docker compose up --build` | [ ] |
| 17 | EvidentlyAI | `POST /drift` or Streamlit button → `reports/drift_report.html` | [ ] |
| 18 | Streamlit dashboard with Evidently | http://localhost:8501 | [ ] |
| 19 | Extra: Airflow (+5%) | http://localhost:8080 — DAGs `shoppers_retrain`, `shoppers_drift` | [ ] |
| 20 | Single `docker compose up` | README quick start | [ ] |

## Quality / process

| # | Requirement | Verify | Status |
|---|-------------|--------|--------|
| 21 | README documentation | `README.md` | [ ] |
| 22 | Production-ready + tests | suite green | [ ] |
| 23 | PEP8 + type hints | Flake8 ≤1%; typed `src/` | [ ] |
| 24 | Coverage ≥95% (src + tests) | `coverage report --fail-under=95` | [ ] |
| 25 | Flake8 line-length 120 | `.flake8` | [ ] |
| 26 | Pyright mild-strict 0 errors (+5%) | `pyright src` | [ ] |
| 27 | ≥50 commits | `git rev-list --count HEAD` | [ ] |
| 28 | Feature branches ≥2 (+2%) | `git branch` | [ ] |
| 29 | Main only via merge (+2%) | merge commits on main | [ ] |
| 30 | Exact `requirements.txt` pins | file present | [ ] |

## Screenshots (in repo)

| # | Shot | Path | Status |
|---|------|------|--------|
| 31 | MLflow runs | `screenshots/mlflow_dashboard.png` | [x] |
| 31b | MLflow metrics | `screenshots/mlflow2.png` | [x] |
| 32 | REST API in operation | `screenshots/api_swagger.png` | [x] |
| 33 | Docker containers | `screenshots/docker.png` | [x] |
| 33b | MinIO artifact store | `screenshots/minio.png` | [x] |
| 34 | Streamlit + Evidently | `screenshots/streamlit_evidently.png` | [x] |
| 35 | Airflow DAG list | `screenshots/aiflow2.png` | [x] |
| 35b | Airflow `shoppers_drift` | `screenshots/airflow1.png` | [x] |

## Moodle submission

| # | Item | Status |
|---|------|--------|
| 36 | Preprocessed dataset in ZIP | [x] `train.csv` + `valid.csv` inside `L6HXIR.zip` |
| 37 | One-page PDF (name, Neptun, screenshot paths, repo URL, notes) | [x] `docs/L6HXIR_submission.pdf` |
| 38 | ZIP named `L6HXIR.zip` | [x] `../L6HXIR.zip` |
| 39 | Extra: live demo (+5%) | [ ] `docs/DEMO.md` (live delivery still pending) |

---

## Correct demo order (fixes “empty” UIs)

MLflow / Streamlit / Airflow look empty until you **generate data**:

1. `docker compose up --build`
2. Open Swagger → **`POST /train`** (wait until metrics return)
3. **`POST /predict`** with ≥1 instance (fills `logs/predictions.jsonl`)  
   - Or trigger Airflow `shoppers_drift` / `POST /drift` (auto-seeds predicts if log empty)
4. Refresh **MLflow** → see run  
5. Open **Streamlit** → Generate drift report  
6. Open **Airflow** → unpause DAGs → trigger `shoppers_retrain` / `shoppers_drift`  
   - Login: `airflow` / `airflow`

### Known failure modes (fixed / mitigated)

| Symptom | Cause | Fix |
|---------|-------|-----|
| `No prediction log at .../predictions.jsonl` | Drift/Streamlit before any predict | Call `/predict` or `/drift?seed_if_empty=true` |
| Airflow 403 + `secret_key` warning | Webserver/scheduler different keys | Shared `AIRFLOW__WEBSERVER__SECRET_KEY` in compose/.env |
| Airflow retrain fails in &lt;1s | Stock Airflow image lacks sklearn | DAGs now call FastAPI over HTTP |
| Train 500: `Invalid Host header` / DNS rebinding | MLflow blocks Host `mlflow:5000` | `--allowed-hosts "*"` on MLflow server |
| MLflow UI “empty” | No `/train` yet against Compose MLflow | Run `/train` with stack up |
