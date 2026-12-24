import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from predict import CLASSES, app, classify

client = TestClient(app)


def jpeg_bytes():
    """A small green JPEG made in memory: enough to go through the whole service."""
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (40, 120, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def test_classify_confident():
    out = classify(np.array([[0.0, 5.0, 0.0]]), CLASSES)
    assert out["label"] == "early_blight" and out["confidence"] > 0.9
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-6


def test_classify_unsure_when_flat():
    assert classify(np.zeros((1, len(CLASSES))), CLASSES)["label"] == "unsure"


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_known_label():
    r = client.post("/predict", files={"file": ("leaf.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["label"] in CLASSES + ["unsure"]


def test_predict_rejects_non_image():
    r = client.post("/predict", files={"file": ("x.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 400


def test_predict_rejects_empty_file():
    r = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert r.status_code == 400