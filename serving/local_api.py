"""
Free local deployment: runs the exact Lambda handler behind Flask, plus a Prometheus
/metrics endpoint for Grafana. No cloud account, no cost.

    pip install -r serving/requirements-local.txt
    set MODEL_DIR=artifacts\\bundle          (Windows)   |   export MODEL_DIR=artifacts/bundle
    python serving/local_api.py             -> http://localhost:8000/health

Same routes as the Lambda version: POST /predict, POST /predict/batch, GET /health.
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

from flask import Flask, Response, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MODEL_DIR", str(ROOT / "artifacts" / "bundle"))
sys.path.insert(0, str(Path(__file__).parent))
import handler  # noqa: E402  (the same code that runs on Lambda)

REQUESTS = Counter("sentiment_requests_total", "HTTP requests", ["route", "status"])
PREDICTIONS = Counter("sentiment_predictions_total", "Predictions by label", ["sentiment", "model_version"])
LOW_CONF = Counter("sentiment_low_confidence_total", "Predictions with confidence below threshold", ["model_version"])
LATENCY = Histogram("sentiment_request_latency_seconds", "End-to-end request latency", ["route"],
                    buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5))
CONFIDENCE = Histogram("sentiment_confidence", "Prediction confidence", buckets=(.5, .6, .7, .8, .9, .95, .99, 1))
MODEL_UP = Gauge("sentiment_model_up", "1 if the model loaded", ["model_version"])

app = Flask(__name__)


class _Ctx:
    def __init__(self):
        self.aws_request_id = str(uuid.uuid4())


def _call(method: str, path: str):
    event = {"rawPath": path, "requestContext": {"http": {"method": method}},
             "body": request.get_data(as_text=True) or None}
    t0 = time.perf_counter()
    r = handler.lambda_handler(event, _Ctx())
    LATENCY.labels(path).observe(time.perf_counter() - t0)
    REQUESTS.labels(path, str(r["statusCode"])).inc()
    body = json.loads(r["body"])
    if r["statusCode"] == 200 and path.startswith("/predict"):
        preds = body.get("predictions", [body])
        ver = body.get("model_version", "unknown")
        for p in preds:
            PREDICTIONS.labels(p["sentiment"], ver).inc()
            CONFIDENCE.observe(p["confidence"])
            if p["confidence"] < handler.LOW_CONFIDENCE:
                LOW_CONF.labels(ver).inc()
    if path == "/health":
        MODEL_UP.labels(body.get("model_version", "none")).set(1 if r["statusCode"] == 200 else 0)
    return Response(r["body"], status=r["statusCode"], mimetype="application/json")


@app.post("/predict")
def predict():
    return _call("POST", "/predict")


@app.post("/predict/batch")
def predict_batch():
    return _call("POST", "/predict/batch")


@app.get("/health")
def health():
    return _call("GET", "/health")


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
