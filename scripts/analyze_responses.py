"""
Sends a fixed set of hand-written test reviews (easy and tricky) to the API and writes
an analysis of the answers: accuracy by category, confidence, latency, and the misses.

    python scripts/analyze_responses.py http://127.0.0.1:8000
Outputs docs/response_analysis.json and docs/response_analysis.md
"""
import json
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

CASES = [
    # (category, expected, text)
    ("clear", "positive", "Excellent quality, works perfectly and arrived two days early."),
    ("clear", "positive", "Best headphones I have owned. The sound is rich and the battery lasts all week."),
    ("clear", "negative", "Stopped working after two days. Complete waste of money."),
    ("clear", "negative", "Arrived broken and customer support never replied to my emails."),
    ("negation", "positive", "Not bad at all, does the job well."),
    ("negation", "positive", "I can't complain, it is exactly what I needed."),
    ("negation", "negative", "Not worth the price. I would not buy it again."),
    ("negation", "negative", "It is not good, the strap broke within a week."),
    ("mixed", "positive", "The setup was a bit confusing, but once running it works great and I love it."),
    ("mixed", "negative", "Looks beautiful, but it overheats constantly and the battery dies in an hour."),
    ("mixed", "negative", "Fast delivery and nice packaging, sadly the product itself is useless."),
    ("sarcasm", "negative", "Oh great, another charger that lasts exactly one day. Just what I wanted."),
    ("sarcasm", "negative", "Wow, five stars for teaching me patience while waiting for it to turn on."),
    ("short", "positive", "Love it!"),
    ("short", "negative", "Junk."),
    ("short", "positive", "Worth every rupee."),
    ("domain", "positive", "The kettle boils water in under two minutes and the auto shut-off works every time."),
    ("domain", "negative", "The phone case cracked when it fell from the table, it offered zero protection."),
    ("comparison", "negative", "My old cheap mouse was better than this expensive one."),
    ("comparison", "positive", "Much better than the brand I used before, and half the price."),
]


def post(base, text):
    req = urllib.request.Request(base + "/predict", data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as r:
        body = json.loads(r.read())
    return body, (time.perf_counter() - t0) * 1000


def main(base):
    base = base.rstrip("/")
    post(base, "warm up")
    rows = []
    for cat, expected, text in CASES:
        body, rtt = post(base, text)
        rows.append({"category": cat, "expected": expected, "predicted": body["sentiment"],
                     "confidence": body["confidence"], "correct": body["sentiment"] == expected,
                     "model_ms": body.get("latency_ms"), "round_trip_ms": round(rtt, 1), "text": text})
    out = Path(__file__).resolve().parent.parent / "docs"
    out.mkdir(exist_ok=True)
    (out / "response_analysis.json").write_text(json.dumps(rows, indent=2))

    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    n_ok = sum(r["correct"] for r in rows)
    lat = [r["model_ms"] for r in rows if r["model_ms"] is not None]
    md = ["# API response analysis", "",
          f"{len(rows)} hand-written reviews sent to `POST /predict` (model "
          f"{json.loads(urllib.request.urlopen(base + '/health').read()).get('model_version')}). "
          f"**{n_ok}/{len(rows)} correct.** Server-side latency: median {statistics.median(lat):.1f} ms, "
          f"max {max(lat):.1f} ms.", "",
          "| Category | Correct | Avg confidence |", "|---|---|---|"]
    for cat, rs in by.items():
        md.append(f"| {cat} | {sum(r['correct'] for r in rs)}/{len(rs)} | "
                  f"{statistics.mean(r['confidence'] for r in rs):.2f} |")
    md += ["", "| | Review | Expected | Predicted | Confidence |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {'✅' if r['correct'] else '❌'} | {r['text']} | {r['expected']} | "
                  f"{r['predicted']} | {r['confidence']:.2f} |")
    (out / "response_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000")
