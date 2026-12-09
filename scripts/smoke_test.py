"""
Calls the deployed API and prints results + latency.

    python scripts/smoke_test.py https://abc123.execute-api.ap-south-1.amazonaws.com
"""
import json
import sys
import time
import urllib.request



def call(base, method, path, body=None):
    req = urllib.request.Request(base + path, method=method,
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            status, data = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, data = e.code, json.loads(e.read() or b"{}")
    print(f"{method} {path} -> {status} in {(time.perf_counter() - t0) * 1000:.0f} ms\n  {data}")
    return status


def main(base):
    base = base.rstrip("/")
    assert call(base, "GET", "/health") == 200
    assert call(base, "POST", "/predict", {"text": "Excellent quality, works perfectly"}) == 200
    assert call(base, "POST", "/predict", {"text": "Stopped working after two days, total waste"}) == 200
    assert call(base, "POST", "/predict/batch", {"texts": ["Love it", "Hate it", "Not bad at all"]}) == 200
    assert call(base, "POST", "/predict", {}) == 400
    print("smoke test passed")


if __name__ == "__main__":
    main(sys.argv[1])
