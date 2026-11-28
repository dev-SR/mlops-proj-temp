#!/usr/bin/env python3
"""Generate demo presentation PPTX for the midterm/live demo (+5%)."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "L6HXIR_demo_presentation.pptx"


def _run(paragraph, text: str, *, size: int = 20, bold: bool = False, color=(30, 30, 30)) -> None:
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(*color)
    run.font.name = "Calibri"


def add_title_slide(prs: Presentation, title: str, lines: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0.7), Inches(2.0), Inches(8.5), Inches(1.4))
    _run(box.text_frame.paragraphs[0], title, size=30, bold=True, color=(15, 55, 95))
    sub = slide.shapes.add_textbox(Inches(0.7), Inches(3.5), Inches(8.5), Inches(2.2))
    tf = sub.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        _run(p, line, size=16, color=(70, 70, 70))


def add_bullets(prs: Presentation, title: str, bullets: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tbox = slide.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(8.8), Inches(0.8))
    _run(tbox.text_frame.paragraphs[0], title, size=26, bold=True, color=(15, 55, 95))
    body = slide.shapes.add_textbox(Inches(0.7), Inches(1.3), Inches(8.6), Inches(5.5))
    tf = body.text_frame
    tf.word_wrap = True
    for i, line in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        _run(p, f"•  {line}", size=18, color=(35, 35, 35))


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    add_title_slide(
        prs,
        "Online Shoppers Purchasing Intention",
        [
            "MLOps semester project demo",
            "Sharukh Rahman · Neptun L6HXIR",
            "https://github.com/dev-SR/mlops-proj-temp",
        ],
    )
    add_bullets(
        prs,
        "Problem & dataset",
        [
            "Binary classification: will a session yield Revenue?",
            "UCI Online Shoppers Purchasing Intention (CC BY 4.0)",
            "4,000-row random sample (seed 42); numeric + categorical features",
            "KPI values not graded — gate + registry prevent silent degradation",
        ],
    )
    add_bullets(
        prs,
        "Architecture (one compose up)",
        [
            "DVC: raw data + prepare → train → evaluate",
            "MLflow: tracking, artifacts, model registry (Staging gate)",
            "FastAPI: POST /train, /predict, /drift + Swagger",
            "Evidently + Streamlit drift UI; Airflow thin HTTP DAGs",
            "Postgres + MinIO + GitHub Actions CI",
        ],
    )
    add_bullets(
        prs,
        "Live demo order",
        [
            "1. docker compose up --build",
            "2. Swagger → POST /train → show metrics + model path",
            "3. POST /predict → logs/predictions.jsonl",
            "4. MLflow UI → run params/metrics/artifacts + registry",
            "5. Streamlit → generate Evidently drift report",
            "6. Airflow → unpause → shoppers_retrain / shoppers_drift",
        ],
    )
    add_bullets(
        prs,
        "Quality gates & bonuses",
        [
            "Tests + coverage ≥95% (src + tests); Flake8 ≤1%; Pyright mild-strict",
            "Pre-commit + GitHub Actions (tests, coverage, Docker image)",
            "≥50 commits; feature branches; main via merge commits",
            "Bonuses: Airflow (+5%), mild-strict Pyright (+5%), branches/merges (+4%)",
        ],
    )
    add_bullets(
        prs,
        "Service URLs (local)",
        [
            "API / Swagger: http://localhost:8000/docs",
            "MLflow: http://localhost:5500",
            "Streamlit: http://localhost:8501",
            "Airflow: http://localhost:8080 (airflow / airflow)",
            "MinIO console: http://localhost:9001",
        ],
    )
    add_bullets(
        prs,
        "Screenshots in repo",
        [
            "screenshots/mlflow_dashboard.png",
            "screenshots/api_swagger.png",
            "screenshots/docker_ps.png",
            "screenshots/streamlit_evidently.png",
            "screenshots/airflow_dashboard.png",
            "Capture after a full train→predict→drift pass (replace placeholders)",
        ],
    )
    add_bullets(
        prs,
        "Takeaways",
        [
            "Business logic lives in src/shoppers/; Streamlit & Airflow stay thin",
            "Promotion only when min_f1 gate passes",
            "Prediction logs feed Evidently; /drift can seed if empty",
            "Questions?",
        ],
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
