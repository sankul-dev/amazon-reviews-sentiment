"""
Tests for the transformer pipeline: ONNX bundle + Lambda handler.

They need a bundle at artifacts/bundle/ (any model). Build a tiny offline one with:
    python training/make_tiny_model.py
    python training/finetune.py --csv data/sample_reviews.csv --model artifacts/tiny-base --out artifacts/tiny-ft --epochs 3 --batch-size 16 --lr 1e-3
    python training/export_onnx.py --model artifacts/tiny-ft --version test
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = Path(os.environ.get("MODEL_DIR", ROOT / "artifacts" / "bundle"))
pytestmark = pytest.mark.skipif(not (BUNDLE / "model.onnx").exists(),
                                reason="no ONNX bundle; see module docstring")
os.environ.setdefault("MODEL_DIR", str(BUNDLE))
sys.path.insert(0, str(ROOT / "serving"))

import handler  # noqa: E402
from inference import SentimentModel  # noqa: E402


class Ctx:
    aws_request_id = "test-req"


def call(method, path, body=None, raw=None):
    event = {"rawPath": path, "requestContext": {"http": {"method": method}},
             "body": raw if raw is not None else (json.dumps(body) if body is not None else None)}
    r = handler.lambda_handler(event, Ctx())
    return r["statusCode"], json.loads(r["body"])


def test_model_predicts_valid_labels():
    m = SentimentModel(BUNDLE)
    out = m.predict(["great product", "terrible, broke in a day"])
    assert len(out) == 2
    for p in out:
        assert p["sentiment"] in ("positive", "negative")
        assert 0.5 <= p["confidence"] <= 1.0
        assert abs(sum(p["scores"].values()) - 1) < 1e-3


def test_long_text_is_truncated_not_crashing():
    m = SentimentModel(BUNDLE)
    out = m.predict(["good " * 2000])
    assert out[0]["truncated"] is True


def test_checksum_mismatch_is_rejected(tmp_path):
    for f in ("model.onnx", "tokenizer.json"):
        (tmp_path / f).write_bytes((BUNDLE / f).read_bytes())
    man = json.loads((BUNDLE / "manifest.json").read_text())
    man["model_sha256"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(RuntimeError):
        SentimentModel(tmp_path)


def test_health():
    status, body = call("GET", "/health")
    assert status == 200 and body["status"] == "UP"


def test_predict_single(capsys):
    status, body = call("POST", "/predict", {"text": "Excellent quality, works great"})
    assert status == 200
    assert body["sentiment"] in ("positive", "negative")
    assert "model_version" in body and "latency_ms" in body
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    emf = [l for l in logs if "_aws" in l]
    assert emf and emf[0]["Predictions"] == 1          # CloudWatch metric emitted
    assert any(l.get("event") == "predict" for l in logs)  # structured log emitted


def test_predict_batch():
    status, body = call("POST", "/predict/batch", {"texts": ["love it", "hate it", "ok"]})
    assert status == 200 and len(body["predictions"]) == 3


@pytest.mark.parametrize("body,raw", [({}, None), ({"text": ""}, None), ({"text": 5}, None),
                                      (None, "not json"), ({"text": "x" * 6000}, None)])
def test_bad_input_returns_400(body, raw):
    status, _ = call("POST", "/predict", body, raw)
    assert status == 400


def test_batch_limit():
    status, _ = call("POST", "/predict/batch", {"texts": ["a"] * 33})
    assert status == 400


def test_unknown_route_404():
    status, _ = call("GET", "/nope")
    assert status == 404
