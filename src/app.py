"""
Flask web app that serves the trained sentiment model.

Routes:
    GET  /             -> web page with a text box
    POST /             -> form submit, shows prediction
    POST /api/predict  -> JSON API: {"text": "..."} -> {"sentiment": "...", "confidence": 0.93}
    GET  /health       -> health check (used by monitoring)
"""
import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
from preprocess import clean_text  # noqa: E402

# ---------- logging: console + rotating file (logs/app.log) ----------
(ROOT / "logs").mkdir(exist_ok=True)
log = logging.getLogger("sentiment-app")
log.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
fh = RotatingFileHandler(ROOT / "logs" / "app.log", maxBytes=1_000_000, backupCount=3)
fh.setFormatter(fmt)
sh = logging.StreamHandler()
sh.setFormatter(fmt)
log.addHandler(fh)
log.addHandler(sh)

app = Flask(__name__, template_folder=str(ROOT / "templates"))

MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"
model = None

def get_model():
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model not found. Run: python src/train.py")
        model = joblib.load(MODEL_PATH)
        log.info("model_loaded path=%s", MODEL_PATH)
    return model

def predict(text: str) -> dict:
    m = get_model()
    cleaned = clean_text(text)
    label = int(m.predict([cleaned])[0])
    # confidence: predict_proba if the model has it, otherwise squash the SVM score
    if hasattr(m, "predict_proba"):
        conf = float(np.max(m.predict_proba([cleaned])[0]))
    else:
        score = float(m.decision_function([cleaned])[0])
        conf = float(1 / (1 + np.exp(-abs(score))))
    return {"sentiment": "positive" if label == 1 else "negative",
            "confidence": round(conf, 3)}

@app.route("/", methods=["GET", "POST"])
def home():
    result, text = None, ""
    if request.method == "POST":
        text = request.form.get("review", "").strip()
        if text:
            result = predict(text)
            log.info("web_predict sentiment=%s confidence=%s chars=%d",
                     result["sentiment"], result["confidence"], len(text))
    return render_template("index.html", result=result, text=text)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    start = time.time()
    data = request.get_json(silent=True)
    if not data or not str(data.get("text", "")).strip():
        log.warning("api_predict status=400 reason=missing_text")
        return jsonify({"error": "Send JSON like {\"text\": \"your review\"}"}), 400
    try:
        result = predict(data["text"])
    except FileNotFoundError as e:
        log.error("api_predict status=503 reason=%s", e)
        return jsonify({"error": str(e)}), 503
    ms = round((time.time() - start) * 1000, 1)
    log.info("api_predict status=200 sentiment=%s confidence=%s latency_ms=%s",
             result["sentiment"], result["confidence"], ms)
    return jsonify({**result, "latency_ms": ms})

@app.route("/health")
def health():
    ok = MODEL_PATH.exists()
    return jsonify({"status": "UP" if ok else "DOWN", "model_present": ok}), (200 if ok else 503)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
