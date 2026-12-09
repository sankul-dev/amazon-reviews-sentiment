"""
Sends a stream of real-looking reviews to the API so the Grafana dashboard has data.

    python scripts/load_test.py http://localhost:8000 --seconds 120 --rps 5
"""
import argparse
import json
import random
import time
import urllib.request

REVIEWS = [
    "Excellent quality, works perfectly", "Stopped working after two days", "Not bad at all, does the job",
    "Battery dies quickly, returning it", "Best purchase this year", "Arrived damaged, support never replied",
    "Good value for money", "Cheap plastic, feels like a toy", "Love it, my whole family uses it",
    "It is okay, nothing special", "I wanted to like it but it failed after a month",
]
p = argparse.ArgumentParser()
p.add_argument("url")
p.add_argument("--seconds", type=int, default=60)
p.add_argument("--rps", type=float, default=5)
a = p.parse_args()
end, n, errors = time.time() + a.seconds, 0, 0
while time.time() < end:
    body = {"text": random.choice(REVIEWS)} if random.random() > 0.05 else {}  # ~5% bad requests on purpose
    req = urllib.request.Request(a.url.rstrip("/") + "/predict", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        errors += 1
    n += 1
    time.sleep(1 / a.rps)
print(f"sent {n} requests, {errors} returned errors (some 400s are intentional)")
