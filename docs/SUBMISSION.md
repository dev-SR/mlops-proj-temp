# Moodle submission checklist (L6HXIR)

ZIP name (when you are ready): `L6HXIR.zip` — **do not pack until screenshots are real and PDF date is final.**

## Pack contents

1. **Preprocessed dataset** — `data/processed/train.csv` + `data/processed/valid.csv` (run `dvc repro` or `POST /train` first).
2. **One-page PDF** — use either:
   - `docs/L6HXIR_submission.pdf` (preferred), or
   - regenerate: `python scripts/generate_submission_pdf.py`
3. **Git link** is inside the PDF. Grant read access to **github@deirf.hu** if the repo is private.
4. If the teacher still cannot read GitHub: a **second ZIP** of the full project **including `.git/`**.

## Generated docs (this repo)

| File | Purpose |
|------|---------|
| `docs/L6HXIR_submission.pdf` | One-page Moodle sheet (name, Neptun, screenshots, URL, remarks) |
| `docs/submission_one_pager.md` | Editable source for the one-pager |
| `docs/L6HXIR_demo_presentation.pptx` | Live demo slides (+5%) |
| `docs/L6HXIR_demo_slides.pdf` | Same deck as Beamer PDF |
| `docs/demo_slides.md` | Pandoc/Beamer source |
| `docs/DEMO.md` | Speaker script + capture checklist |
| `docs/REQUIREMENTS_CHECKLIST.md` | Requirement matrix |

Regenerate presentation:

```bash
python scripts/generate_demo_presentation.py
pandoc docs/demo_slides.md -t beamer -o docs/L6HXIR_demo_slides.pdf
```

## Before ZIP

- [ ] Replace placeholder PNGs under `screenshots/` with live captures
- [ ] Confirm `data/processed/*.csv` exist
- [ ] Invite `github@deirf.hu` (or prepare full `.git` ZIP)
- [ ] Optional: update the PDF date in `scripts/generate_submission_pdf.py` and re-run
- [ ] Build `L6HXIR.zip` (submission step — not done yet)

## Demo outline (+5%)

See `docs/DEMO.md`. Short path:

1. `docker compose up --build`
2. Swagger → `POST /train` → metrics
3. `POST /predict` → prediction log
4. MLflow → run + registered model
5. Streamlit → Evidently drift report
6. Airflow → `shoppers_retrain` / `shoppers_drift`
