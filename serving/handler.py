"""
AWS Lambda handler behind an API Gateway HTTP API (payload format 2.0).

    POST /predict        {"text": "..."}                    -> one prediction
    POST /predict/batch  {"texts": ["...", "..."]} (<= 32)  -> list of predictions
    GET  /health         -> model status + version

Observability:
  * one structured JSON log line per request (CloudWatch Logs Insights friendly)
  * CloudWatch custom metrics via Embedded Metric Format (no extra API calls, no SDK)
"""
import json
import logging
import os
import time

from inference import SentimentModel, fetch_bundle

MAX_CHARS = int(os.environ.get("MAX_CHARS", "5000"))
MAX_BATCH = int(os.environ.get("MAX_BATCH", "32"))
LOW_CONFIDENCE = float(os.environ.get("LOW_CONFIDENCE", "0.6"))
NAMESPACE = os.environ.get("METRICS_NAMESPACE", "ReviewSentiment")
SERVICE = os.environ.get("SERVICE_NAME", "review-sentiment")

log = logging.getLogger()
log.setLevel(logging.INFO)

_model = None
_cold = True


def get_model() -> SentimentModel:
    global _model
    if _model is None:
        _model = SentimentModel(fetch_bundle())
        _log({"event": "model_loaded", "version": _model.version, "load_ms": _model.load_ms})
    return _model


def _log(obj: dict):
    print(json.dumps({"service": SERVICE, **obj}))


def _emit_metrics(dims: dict, values: dict, units: dict):
    """CloudWatch Embedded Metric Format: a JSON log line that CloudWatch turns into metrics."""
    print(json.dumps({
        "_aws": {"Timestamp": int(time.time() * 1000), "CloudWatchMetrics": [{
            "Namespace": NAMESPACE,
            "Dimensions": [list(dims.keys())],
            "Metrics": [{"Name": k, "Unit": units.get(k, "Count")} for k in values],
        }]},
        **dims, **values,
    }))


def _resp(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"Content-Type": "application/json"},
            "body": json.dumps(body)}


def _parse_body(event):
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        import base64
        body = base64.b64decode(body).decode("utf-8", "replace")
    try:
        return json.loads(body) if body else None
    except json.JSONDecodeError:
        return None


def _validate_texts(texts):
    if not isinstance(texts, list) or not texts:
        return "Send JSON like {\"text\": \"your review\"}"
    if len(texts) > MAX_BATCH:
        return f"At most {MAX_BATCH} texts per request"
    for t in texts:
        if not isinstance(t, str) or not t.strip():
            return "Every text must be a non-empty string"
        if len(t) > MAX_CHARS:
            return f"Each text must be at most {MAX_CHARS} characters"
    return None


def lambda_handler(event, context):
    global _cold
    cold, _cold = _cold, False
    start = time.perf_counter()
    http = event.get("requestContext", {}).get("http", {})
    method, path = http.get("method", "GET"), event.get("rawPath", "/")
    request_id = getattr(context, "aws_request_id", "local")
    route = f"{method} {path}"

    try:
        if route == "GET /health":
            try:
                m = get_model()
                return _resp(200, {"status": "UP", "model_version": m.version,
                                   "metrics": m.manifest.get("metrics")})
            except Exception as e:  # model missing in S3, bad checksum, etc.
                _log({"event": "health", "status": "DOWN", "error": str(e), "request_id": request_id})
                return _resp(503, {"status": "DOWN", "error": "model unavailable"})

        if method == "POST" and path in ("/predict", "/predict/batch"):
            data = _parse_body(event)
            if not isinstance(data, dict):
                return _bad(route, request_id, "Body must be JSON")
            texts = data.get("texts") if path.endswith("/batch") else (
                [data["text"]] if isinstance(data.get("text"), str) else None)
            err = _validate_texts(texts)
            if err:
                return _bad(route, request_id, err)

            m = get_model()
            t0 = time.perf_counter()
            preds = m.predict([t.strip() for t in texts])
            model_ms = round((time.perf_counter() - t0) * 1000, 2)
            total_ms = round((time.perf_counter() - start) * 1000, 2)

            low = sum(p["confidence"] < LOW_CONFIDENCE for p in preds)
            pos = sum(p["sentiment"] == "positive" for p in preds)
            _emit_metrics({"Service": SERVICE, "ModelVersion": m.version},
                          {"Predictions": len(preds), "PositivePredictions": pos,
                           "NegativePredictions": len(preds) - pos, "LowConfidence": low,
                           "ModelLatencyMs": model_ms, "ColdStart": int(cold)},
                          {"ModelLatencyMs": "Milliseconds"})
            _log({"event": "predict", "route": route, "status": 200, "n": len(preds),
                  "positive": pos, "low_confidence": low, "model_ms": model_ms, "total_ms": total_ms,
                  "chars": sum(len(t) for t in texts), "cold_start": cold,
                  "model_version": m.version, "request_id": request_id})
            meta = {"model_version": m.version, "latency_ms": total_ms}
            if path.endswith("/batch"):
                return _resp(200, {"predictions": preds, **meta})
            return _resp(200, {**preds[0], **meta})

        return _resp(404, {"error": f"No route {route}"})
    except Exception as e:
        _log({"event": "error", "route": route, "status": 500, "error": repr(e), "request_id": request_id})
        _emit_metrics({"Service": SERVICE}, {"ServerErrors": 1}, {})
        return _resp(500, {"error": "internal error", "request_id": request_id})


def _bad(route, request_id, msg):
    _log({"event": "bad_request", "route": route, "status": 400, "reason": msg, "request_id": request_id})
    return _resp(400, {"error": msg})
