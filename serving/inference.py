"""
Framework-free inference: `tokenizers` + `onnxruntime` + numpy only, so the Lambda
package stays small (no torch, no transformers).

The model bundle (model.onnx, tokenizer.json, manifest.json) is read from:
  1. MODEL_DIR (local folder)            - tests / local runs
  2. s3://MODEL_BUCKET/MODEL_KEY (zip)   - Lambda; cached in /tmp across warm invocations
"""
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", "/tmp/model"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_bundle() -> Path:
    """Return a local folder holding the bundle, downloading it from S3 if needed."""
    local = os.environ.get("MODEL_DIR")
    if local:
        return Path(local)
    bucket, key = os.environ["MODEL_BUCKET"], os.environ["MODEL_KEY"]
    if (CACHE_DIR / "manifest.json").exists():
        return CACHE_DIR
    import boto3  # available in the Lambda runtime; imported lazily for local tests
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zpath = CACHE_DIR.parent / "model_bundle.zip"
    boto3.client("s3").download_file(bucket, key, str(zpath))
    with zipfile.ZipFile(zpath) as z:
        z.extractall(CACHE_DIR)
    zpath.unlink()
    return CACHE_DIR


class SentimentModel:
    def __init__(self, bundle_dir: Path):
        t0 = time.perf_counter()
        self.manifest = json.loads((bundle_dir / "manifest.json").read_text())
        model_path = bundle_dir / "model.onnx"
        expected = self.manifest.get("model_sha256")
        if expected and _sha256(model_path) != expected:
            raise RuntimeError("model.onnx checksum does not match manifest.json")
        self.labels = self.manifest["labels"]
        self.max_length = int(self.manifest.get("max_length", 256))
        self.tokenizer = Tokenizer.from_file(str(bundle_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        pad_id = self.tokenizer.token_to_id("[PAD]") or 0
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "0"))  # 0 = use all vCPUs
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.load_ms = round((time.perf_counter() - t0) * 1000, 1)

    @property
    def version(self) -> str:
        return self.manifest.get("version", "unknown")

    def predict(self, texts: list[str]) -> list[dict]:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        logits = logits - logits.max(-1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
        out = []
        for row, e in zip(probs, enc):
            i = int(row.argmax())
            out.append({
                "sentiment": self.labels[i],
                "confidence": round(float(row[i]), 4),
                "scores": {lbl: round(float(p), 4) for lbl, p in zip(self.labels, row)},
                "truncated": len(e.overflowing) > 0,
            })
        return out
