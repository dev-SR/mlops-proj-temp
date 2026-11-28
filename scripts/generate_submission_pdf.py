#!/usr/bin/env python3
"""Generate the one-page Moodle submission PDF (L6HXIR)."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "L6HXIR_submission.pdf"


class OnePager(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "L6HXIR - Online Shoppers Purchasing Intention MLOps - page 1/1", align="C")


def main() -> None:
    pdf = OnePager(format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    pdf.set_margins(14, 12, 14)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 8, "Semester project submission", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "DEIRF MLOps - Online Shoppers Purchasing Intention", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "Student", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for line in (
        "Name: Sharukh Rahman",
        "Neptun: L6HXIR",
        "Date: 2026-11-28",
    ):
        pdf.cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "Git repository", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(
        0,
        5,
        "URL: https://github.com/dev-SR/mlops-proj-temp\n"
        "Please grant read access to github@deirf.hu if the repository is private.\n"
        "Dataset: UCI Online Shoppers Purchasing Intention (CC BY 4.0), "
        "4000-row sample (seed 42).",
    )
    pdf.ln(1)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "Screenshot locations (in the Git repository)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    rows = [
        ("MLflow dashboard", "screenshots/mlflow_dashboard.png"),
        ("REST API (Swagger)", "screenshots/api_swagger.png"),
        ("Docker Compose", "screenshots/docker_ps.png"),
        ("Streamlit + Evidently", "screenshots/streamlit_evidently.png"),
        ("Airflow DAGs", "screenshots/airflow_dashboard.png"),
    ]
    col_w = (pdf.epw * 0.38, pdf.epw * 0.62)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(col_w[0], 5, "Evidence", border=1)
    pdf.cell(col_w[1], 5, "Path", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for label, path in rows:
        pdf.cell(col_w[0], 5, label, border=1)
        pdf.cell(col_w[1], 5, path, border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "Remarks / important notes", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        4.5,
        "- Single command: docker compose up --build (API, MLflow, Streamlit, Airflow, Postgres, MinIO).\n"
        "- Bonuses: Airflow; Pyright mild-strict; feature branches + merge-only main; demo slides in docs/.\n"
        "- Quality: coverage >=95%, Flake8, Pyright on src/, GitHub Actions CI, DVC for raw data.\n"
        "- Ops (fixed in repo): Airflow DAGs are thin HTTP clients to FastAPI; shared Airflow secret_key; "
        "MLflow --allowed-hosts '*'; /drift can seed stratified predicts if log empty.\n"
        "- Preprocessed files for Moodle ZIP: data/processed/train.csv and valid.csv "
        "(run dvc repro or POST /train first).\n"
        "- Replace placeholder PNGs with live captures before final ZIP "
        "(compose up -> /train -> /predict -> Streamlit/Airflow).\n"
        "- AI: Cursor/Composer used for scaffolding and tests; described in README; reviewed by author.\n",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
