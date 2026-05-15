# CG vs PG Frontend (Flask Only)

This project now uses a single Flask frontend for inference.

## What changed

- Streamlit frontend flow was removed from the project usage path.
- Flask is the only supported web UI.
- Launch command is now `python app/flask_app.py` (or `python app/main_app.py`).

## Run the frontend

```bash
pip install -r requirements.txt
python app/flask_app.py
```

Open: `http://127.0.0.1:5000/`

## Features in the Flask UI

- Single image upload (`png`, `jpg`, `jpeg`, `webp`, `bmp`, `tiff`)
- CG vs PG prediction
- Confidence score and per-class probabilities
- Latest saved confusion matrix preview (if available)

## Optional training/evaluation before frontend

```bash
python -m src.train
python -m src.evaluate
```
