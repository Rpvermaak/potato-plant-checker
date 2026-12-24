"""Potato plant checker web service.

Run locally:  uv run uvicorn predict:app --port 9696
Then open http://localhost:9696/docs to upload a photo.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, UploadFile

from preprocess import load_image, prepare_image

MODEL_DIR = Path(__file__).parent / "model"
THRESHOLD = 0.6                     # below this top probability the answer is "unsure"

# Loaded once at start-up, not on every request.
CLASSES = json.loads((MODEL_DIR / "classes.json").read_text())
session = ort.InferenceSession(str(MODEL_DIR / "potato_checker.onnx"))

app = FastAPI(title="Potato Plant Checker")


def classify(logits: np.ndarray, classes: list[str], threshold: float = THRESHOLD) -> dict:
    """Turn the model's raw scores into a label, a confidence and all class probabilities."""
    z = logits[0] - logits[0].max()                 # subtract the max so exp() can't overflow
    probs = np.exp(z) / np.exp(z).sum()             # softmax: scores -> probabilities that sum to 1
    top = int(probs.argmax())
    confidence = float(probs[top])
    label = classes[top] if confidence >= threshold else "unsure"
    return {
        "label": label,
        "confidence": confidence,
        "probabilities": {c: float(p) for c, p in zip(classes, probs)},
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile):
    data = file.file.read()
    try:
        img = load_image(data)                      # EXIF rotation + RGB; ValueError if not an image
    except ValueError:
        raise HTTPException(status_code=400, detail="Upload a JPEG or PNG photo")
    logits = session.run(None, {"input": prepare_image(img)})[0]
    return classify(logits, CLASSES)
