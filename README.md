# Amazon Reviews Sentiment Analysis Classifier

A text classification pipeline that reads an Amazon product review and predicts whether it is **positive** or **negative**. The best model is served through a **Flask** web app with a simple web page, a JSON REST API, a health-check endpoint and file logging.

**Tech:** Python · scikit-learn · NLP (TF-IDF) · Flask · pandas · pytest

---

## How it works

```
review text ──► clean_text() ──► TF-IDF vectoriser ──► classifier ──► positive / negative + confidence
               lowercase,        turns words and        Naive Bayes,
               strip URLs/HTML,  word-pairs into        Logistic Regression,
               punctuation,      numbers                Linear SVM
               stopwords                                (best one is saved)
```

1. **Labelling** – 4–5 stars = positive, 1–2 stars = negative, 3 stars dropped (neutral and ambiguous).
2. **Cleaning** – lowercase, remove URLs, HTML and punctuation, and remove common stopwords, but keep negations such as *not*, *no* and *never*, because they change the meaning.
3. **Features** – TF-IDF on single words and word pairs (bigrams), so phrases like "not good" are captured.
4. **Model selection** – three classifiers are trained on an 80/20 stratified split and the one with the best **F1 score** is saved to `models/sentiment_model.joblib`. Metrics are written to `models/metrics.json`.
5. **Serving** – Flask loads the saved pipeline once and serves predictions.

## Project structure

```
amazon-reviews-sentiment/
├── data/
│   ├── make_sample_data.py   # creates a small demo dataset (runs offline)
│   ├── sample_reviews.csv
│   └── download_data.py      # downloads the real Amazon Polarity dataset
├── src/
│   ├── preprocess.py         # cleaning + labelling
│   ├── train.py              # trains, compares, saves best model
│   └── app.py                # Flask app: web UI, /api/predict, /health, logging
├── templates/index.html
├── tests/test_app.py         # unit + API tests
├── requirements.txt
└── README.md
```

## Run it

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python src/train.py               # trains on the sample data
python src/app.py                 # open http://localhost:5000
```

### Train on the real dataset (recommended)

```bash
pip install datasets
python data/download_data.py          # saves 50,000 real reviews
python src/train.py data/amazon_reviews.csv
```

> The bundled `sample_reviews.csv` is a small template-generated demo set, so every model scores close to 100% on it. Use the real dataset for meaningful accuracy numbers. The results are written to `models/metrics.json`.

## API

| Method | Endpoint | Body | Response |
|---|---|---|---|
| POST | `/api/predict` | `{"text": "Broke after a week"}` | `{"sentiment": "negative", "confidence": 0.97, "latency_ms": 2.1}` |
| GET | `/health` | – | `{"status": "UP", "model_present": true}` |

Bad input returns **400**. If the model file is missing, the API returns **503** and `/health` reports DOWN.

```bash
curl -X POST http://localhost:5000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Excellent quality, works perfectly"}'
```

## Logging

Every request is logged to the console and to `logs/app.log` (rotating, 1 MB × 3 files) in a `key=value` format that is easy to grep:

```
2026-12-05 00:35:48 INFO api_predict status=200 sentiment=positive confidence=0.975 latency_ms=1.7
2026-12-05 00:35:48 WARNING api_predict status=400 reason=missing_text
```

```bash
grep "status=4\|status=5" logs/app.log     # find failed requests
```

## Tests

```bash
python -m pytest -q
```

## Possible improvements
- Handle sarcasm and mixed reviews (v2 below moves to DistilBERT, which handles context like "not bad" better).
- Add a 3-class model (positive / neutral / negative).
- Containerise with Docker and add a Grafana dashboard on the request logs.

---

## v2: fine-tuned DistilBERT, deployed for free

The TF-IDF model above is the **baseline**. v2 fine-tunes **DistilBERT** on real Amazon reviews (Colab GPU), exports it to **int8-quantized ONNX**, and serves the same model three ways, all **free**:

1. **Live demo on GitHub Pages**: the model runs in the visitor's browser with transformers.js (no server).
2. **Local API** with **Prometheus + Grafana** monitoring and alert rules.
3. **AWS Lambda template** (SAM): deploy-ready code only, not deployed (zero-cost rule).

**Tech:** PyTorch · Hugging Face Transformers · ONNX Runtime · transformers.js · Flask · Prometheus · Grafana · Docker · GitHub Actions · AWS SAM · pytest

```
training/finetune.py           fine-tune (Colab GPU, or CPU smoke run)
training/export_onnx.py        ONNX + int8 + parity check -> artifacts/model_bundle.zip and web/model/
training/make_tiny_model.py    tiny offline model for tests/CI
serving/inference.py           tokenizers + onnxruntime inference (no torch)
serving/handler.py             request handling, JSON logs, metrics (same code locally and on Lambda)
serving/local_api.py           Flask server + Prometheus /metrics
web/index.html                 in-browser demo (GitHub Pages)
monitoring/                    docker-compose, Prometheus config + alerts, Grafana dashboard
infra/template.yaml            optional AWS version (not deployed)
.github/workflows/             CI tests + Pages deploy
notebooks/train_on_colab.ipynb
docs/DEPLOY_PLAN.md            free deployment steps, monitoring, design decisions
```

### API

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/predict` | `{"text": "Broke after a week"}` | `{"sentiment": "negative", "confidence": 0.98, "scores": {...}, "truncated": false, "model_version": "v1", "latency_ms": 41.2}` |
| POST | `/predict/batch` | `{"texts": ["...", "..."]}` (max 32) | `{"predictions": [...], "model_version": "v1", "latency_ms": ...}` |
| GET | `/health` | – | `{"status": "UP", "model_version": "v1", "metrics": {...}}` |
| GET | `/metrics` | – | Prometheus metrics (local API) |

### Test the whole pipeline offline (no GPU, no downloads)

```bash
pip install -r requirements-dev.txt -r serving/requirements-local.txt
python training/make_tiny_model.py
python training/finetune.py --csv data/sample_reviews.csv --model artifacts/tiny-base --out artifacts/tiny-ft --epochs 3 --batch-size 16 --lr 1e-3
python training/export_onnx.py --model artifacts/tiny-ft --version test --web-out artifacts/web-test
python src/train.py && python -m pytest -q
```

Deploying for free: see [docs/DEPLOY_PLAN.md](docs/DEPLOY_PLAN.md).

## Results: API response analysis and live monitoring

I sent 20 hand-written reviews, from easy to tricky, to the running API using `scripts/analyze_responses.py`. **17/20 were correct**, with a median server-side latency of 13.9 ms. The model handles negation, mixed reviews, very short reviews and comparisons well. It gets **sarcasm** wrong, and with high confidence, which is the clearest next thing to improve with more training data. Full table: [docs/response_analysis.md](docs/response_analysis.md) (raw data: [JSON](docs/response_analysis.json)).

![API response analysis](docs/screenshots/response_analysis.png)

Grafana dashboard under live traffic from `scripts/load_test.py` (4 requests/s), running on the local Docker monitoring stack:

![Grafana dashboard](docs/screenshots/grafana_dashboard.png)

| Prometheus: scrape target up | Prometheus: 5 alert rules loaded |
|---|---|
| ![Prometheus targets](docs/screenshots/prometheus_targets.png) | ![Prometheus alerts](docs/screenshots/prometheus_alerts.png) |
