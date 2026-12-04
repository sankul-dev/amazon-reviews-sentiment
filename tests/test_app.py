import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from preprocess import clean_text, rating_to_label  # noqa: E402
from app import app  # noqa: E402

def test_clean_text_removes_noise():
    assert clean_text("GREAT product!!! <br> http://x.com 10/10") == "great product"

def test_clean_text_keeps_not():
    assert "not" in clean_text("This is not good")

def test_rating_to_label():
    assert rating_to_label(5) == 1
    assert rating_to_label(1) == 0
    assert rating_to_label(3) is None

def test_health():
    r = app.test_client().get("/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "UP"

def test_api_positive():
    r = app.test_client().post("/api/predict", json={"text": "Excellent quality, love it, works great"})
    assert r.status_code == 200
    assert r.get_json()["sentiment"] == "positive"

def test_api_negative():
    r = app.test_client().post("/api/predict", json={"text": "Broke after one week, waste of money"})
    assert r.get_json()["sentiment"] == "negative"

def test_api_missing_text_returns_400():
    r = app.test_client().post("/api/predict", json={})
    assert r.status_code == 400
