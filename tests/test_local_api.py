"""Local (free) deployment: Flask wrapper + Prometheus metrics. Needs the same bundle as test_lambda.py."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = Path(os.environ.get("MODEL_DIR", ROOT / "artifacts" / "bundle"))
pytestmark = pytest.mark.skipif(not (BUNDLE / "model.onnx").exists(), reason="no ONNX bundle")
os.environ.setdefault("MODEL_DIR", str(BUNDLE))
sys.path.insert(0, str(ROOT / "serving"))

from local_api import app  # noqa: E402


def test_predict_and_metrics():
    c = app.test_client()
    assert c.get("/health").status_code == 200
    r = c.post("/predict", json={"text": "works great"})
    assert r.status_code == 200 and r.get_json()["sentiment"] in ("positive", "negative")
    assert c.post("/predict", json={}).status_code == 400
    m = c.get("/metrics").get_data(as_text=True)
    assert 'sentiment_requests_total{route="/predict",status="200"}' in m
    assert 'sentiment_requests_total{route="/predict",status="400"}' in m
    assert "sentiment_predictions_total" in m
    assert "sentiment_model_up" in m
