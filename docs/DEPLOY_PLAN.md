# Deploy plan: 100% free

**Rule for this project: nothing here may cost money.** Every step below is free and needs
no credit card. The AWS template stays in the repo as "deploy-ready" code you can explain in
interviews, but it is **not** part of the plan and should not be deployed.

## What runs where

```
  Google Colab (free T4 GPU)          GitHub (free, public repo)                 Your laptop (free)
 ┌───────────────────────────┐       ┌─────────────────────────────────┐       ┌──────────────────────────────────┐
 │ finetune.py  DistilBERT   │       │ Actions CI: tests on every push │       │ local_api.py (Flask)             │
 │ export_onnx.py int8 ONNX  │──────►│ Pages: web/ = live demo         │       │   same handler as Lambda         │
 │  → model_bundle.zip       │       │   model runs in the visitor's   │       │   /predict /predict/batch        │
 │  → web_model.zip          │       │   browser (transformers.js)     │       │   /health /metrics               │
 └───────────────────────────┘       └─────────────────────────────────┘       │ Prometheus: scrape + 5 alerts    │
                                                                              │ Grafana: dashboard               │
                                                                              └──────────────────────────────────┘
```

| Piece | Free service | Why it is free |
|---|---|---|
| Training | Google Colab T4 GPU (or Kaggle, 30 GPU h/week) | Free tier; ~20 min per run |
| Code + CI | GitHub public repo + Actions | Unlimited Actions minutes on public repos |
| Live demo | GitHub Pages | Static hosting; the model (~65 MB) downloads once and runs in the browser, so there is no server to pay for |
| API + monitoring | Your laptop: Flask + Prometheus + Grafana | Open source, runs locally |

Things I checked and ruled out: Hugging Face Spaces no longer gives new free accounts Docker/Gradio
hosting (forum reports from mid-2026 say it needs PRO; only static Spaces stay free). AWS needs a card
on sign-up and some pieces (CloudWatch custom metrics, dashboard) can bill after free limits.

## Steps

1. **Train (free):** open `notebooks/train_on_colab.ipynb` in Colab, choose T4 GPU, run all. It downloads
   `model_bundle.zip` and `web_model.zip`.
2. **Unzip on your laptop:** `model_bundle.zip` → `artifacts/bundle/`, `web_model.zip` → `web/` (gives `web/model/`).
3. **Run the API locally:**
   ```powershell
   pip install -r serving/requirements-local.txt
   $env:MODEL_DIR="artifacts/bundle"; python serving/local_api.py
   python scripts/smoke_test.py http://localhost:8000
   ```
4. **Monitoring (choose one):**
   - With Docker Desktop: `docker compose -f monitoring/docker-compose.yml up --build`, then open Grafana at
     http://localhost:3000 (dashboard "Review Sentiment API") and run `python scripts/load_test.py http://localhost:8000`.
   - Without Docker (saves disk space): run Prometheus and Grafana as Windows programs (you already have a
     `grafana-10.4.0` folder in Downloads). In `monitoring/prometheus.yml` change the target to `localhost:8000`,
     add Prometheus as a data source in Grafana, and import `monitoring/grafana/provisioning/dashboards/review-sentiment.json`.
   - Take screenshots of the dashboard during the load test for your README and LinkedIn post.
5. **Publish (free):** push the project to a **public** GitHub repo. Settings → Pages → Source: GitHub Actions.
   The `pages` workflow publishes `web/` and refuses to publish the tiny test model by mistake.
   Your demo link will be `https://<your-username>.github.io/<repo-name>/`.

## Monitoring that runs for free

- **Metrics** (`/metrics`): requests by route and status, latency histogram, predictions by sentiment,
  confidence histogram, low-confidence count, model-loaded gauge.
- **Alerts** (`monitoring/alerts.yml`): API down, model not loaded, error rate >5%, p95 latency >500 ms,
  low-confidence share >25% in an hour (a cheap data-drift signal).
- **Logs:** one JSON line per request (route, status, latency, model version, request id).

## Design decisions (interview talking points)

| Decision | Why |
|---|---|
| DistilBERT over BERT-base | ~40% smaller, ~60% faster, ~97% of BERT's accuracy. Good fit for CPU and browser inference. |
| ONNX + int8 quantization | ~4x smaller (~255 MB → ~65 MB), faster on CPU; the export checks it still agrees with PyTorch. |
| One model bundle, three targets | The same ONNX file serves the browser demo, the local API and (optionally) Lambda. |
| No torch at serving time | `onnxruntime` + `tokenizers` only: a 117 MB package instead of over 700 MB. |
| SHA-256 in the manifest | The API refuses a corrupted or swapped model file. |
| Low-confidence alert | A production signal for drift that needs no labels. |

## Optional, not part of the plan: AWS

`infra/template.yaml` (SAM) describes the same API on Lambda + API Gateway + S3 + CloudWatch. It passes
`cfn-lint` and is useful to explain in interviews, but **do not deploy it**: AWS needs a card and could bill.
