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
- Handle sarcasm and mixed reviews, for example with a transformer model such as DistilBERT.
- Add a 3-class model (positive / neutral / negative).
- Containerise with Docker and add a Grafana dashboard on the request logs.
