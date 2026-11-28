---
title: "Online Shoppers Purchasing Intention"
author: "Sharukh Rahman · L6HXIR"
theme: Madrid
colortheme: dolphin
fontsize: 11pt
---

# Online Shoppers Purchasing Intention

MLOps semester project demo

Sharukh Rahman · Neptun **L6HXIR**

https://github.com/dev-SR/mlops-proj-temp

---

# Problem \& dataset

- Binary classification: session yields **Revenue**?
- UCI Online Shoppers Purchasing Intention (CC BY 4.0)
- 4,000-row sample (seed 42); numeric + categorical features
- KPI values not graded -- **gate + registry** prevent silent degradation

---

# Architecture (one `compose up`)

- **DVC:** raw data + prepare -> train -> evaluate
- **MLflow:** tracking, artifacts, model registry
- **FastAPI:** `/train`, `/predict`, `/drift` + Swagger
- **Evidently + Streamlit;** Airflow thin HTTP DAGs
- Postgres + MinIO + GitHub Actions CI

---

# Live demo order

1. `docker compose up --build`
2. Swagger -> `POST /train`
3. `POST /predict` -> prediction log
4. MLflow -> run + registry
5. Streamlit -> Evidently drift
6. Airflow -> `shoppers_retrain` / `shoppers_drift`

---

# Quality gates \& bonuses

- Coverage >=95%; Flake8; Pyright mild-strict
- Pre-commit + GitHub Actions
- Min. 50 commits; feature branches; merge-only main
- Bonuses: Airflow, mild-strict Pyright, branches/merges

---

# Local URLs

- API: http://localhost:8000/docs
- MLflow: http://localhost:5500
- Streamlit: http://localhost:8501
- Airflow: http://localhost:8080 (`airflow` / `airflow`)

---

# Screenshots in repo

- `screenshots/mlflow_dashboard.png`
- `screenshots/api_swagger.png`
- `screenshots/docker_ps.png`
- `screenshots/streamlit_evidently.png`
- `screenshots/airflow_dashboard.png`

---

# Takeaways

- Logic in \texttt{src/shoppers/}; Streamlit and Airflow stay thin
- Promote only when \texttt{min\_f1} gate passes
- Prediction logs feed Evidently
- Questions?
