# Results and analysis (model v1)

## 1. Offline evaluation

DistilBERT (`distilbert-base-uncased`) fine-tuned on `fancyzhx/amazon_polarity`, 40,000 training reviews, 2 epochs, max length 256, free Colab T4 GPU (458 s). Evaluated on 5,000 held-out reviews:

| Metric | Value |
|---|---|
| Accuracy | **0.9508** |
| F1 | **0.9518** |
| Precision | 0.9506 |
| Recall | 0.9529 |
| Eval loss | 0.1396 |

Exported to int8 ONNX (67 MB): predictions match the PyTorch model on 100% of the parity-check samples. Raw numbers: [metrics_v1.json](metrics_v1.json).

## 2. Behaviour on hand-written reviews

20 reviews chosen to probe known weak spots, sent to the running API: **17/20 correct** ([full table](response_analysis.md), [raw JSON](response_analysis.json)).

| Category | Correct | What it tells us |
|---|---|---|
| clear, short | 7/7 | Easy cases are solved, with ~0.99 confidence. |
| negation ("not bad", "can't complain") | 4/4 | Contextual model handles negation, which bag-of-words models often miss. |
| mixed ("looks beautiful, but…") | 3/3 | It weighs the clause about the product itself over packaging or looks. |
| comparison | 2/2 | Right, but confidence drops to 0.62 on "old cheap mouse was better", so it is unsure. |
| domain | 1/2 | Missed a factual, keyword-free positive kettle review, at 0.52 (a coin toss). |
| **sarcasm** | **0/2** | Wrong **and confident** (0.92 to 0.97). "Oh great… just what I wanted" reads as positive. |

**Takeaways**
- Sarcasm is the main failure mode. The model reacts to positive words ("great", "five stars") and misses the irony. This is a known limit of polarity-trained models; the fix is training data with sarcasm (e.g. a sarcasm-labelled set or hard-example mining) rather than more epochs.
- Low confidence is a useful signal: the two uncertain cases (0.52, 0.62) are exactly where a human should look. The API exposes this as the `low confidence share` metric, and Prometheus alerts on drift when it rises.
- Plain, factual reviews without sentiment words are hard. A neutral class or a confidence threshold ("unsure") would be more honest than forcing positive/negative.

## 3. Serving performance

| Where | Latency |
|---|---|
| Local API (ONNX Runtime, laptop CPU) | median 13.9 ms, p95 ~23 ms under a 4 req/s load test |
| Browser demo (transformers.js, WASM) | ~30 to 100 ms per review after a ~19 s first load (model download) |

## 4. Monitoring

Prometheus scrapes `/metrics`; Grafana shows uptime, request rate, error rate, p50/p95 latency, predictions by sentiment and the low-confidence share. Five alert rules: `ApiDown`, `ModelNotLoaded`, `HighErrorRate`, `SlowPredictions`, `LowConfidenceDrift`. All were inactive (healthy) during the load test.

## 5. Screenshots

| | |
|---|---|
| ![Demo: positive](screenshots/demo-positive.jpg) | ![Demo: negative](screenshots/demo-negative.jpg) |
| Live demo, negation handled ("Not bad at all…" → positive 99%) | Live demo, mixed review → negative 97% |

![API response analysis](screenshots/response_analysis.png)

*The 20 hand-written reviews, misses in red.*

![Grafana dashboard under load](screenshots/grafana_dashboard.png)

*Grafana during the 4 req/s load test: API up, ~460 to 590 requests/min, p95 about 20 ms, 0% errors.*

![Prometheus alert rules](screenshots/prometheus_alerts.png)

*Prometheus: all five alert rules loaded and inactive.*

![Prometheus scrape target](screenshots/prometheus_targets.png)

*Prometheus: the API scrape target is UP.*
