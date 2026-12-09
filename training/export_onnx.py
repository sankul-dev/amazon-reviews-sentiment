"""
Exports a fine-tuned model to ONNX, applies int8 dynamic quantization, checks that
the quantized model agrees with PyTorch, and writes a deployable bundle:

    artifacts/bundle/
        model.onnx        int8 quantized (~4x smaller than fp32)
        tokenizer.json    fast tokenizer, loaded by the `tokenizers` library in Lambda
        manifest.json     labels, max_length, sha256, metrics, version
    artifacts/model_bundle.zip   <- what the API (local or Lambda) loads
    web/model/                   <- transformers.js layout for the free in-browser demo

    python training/export_onnx.py --model artifacts/finetuned --version v1
"""
import argparse
import hashlib
import json
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

PARITY_TEXTS = [
    "Excellent quality, works perfectly and arrived early.",
    "Broke after one week. Complete waste of money.",
    "Not bad at all, does the job.",
    "I wanted to like it but it is not good.",
    "The battery dies in two hours, returning it.",
    "Best purchase I have made this year!",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "artifacts" / "finetuned"))
    p.add_argument("--out", default=str(ROOT / "artifacts" / "bundle"))
    p.add_argument("--version", default="v1")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--no-quantize", action="store_true")
    p.add_argument("--web-out", default=str(ROOT / "web" / "model"),
                   help="also write a transformers.js layout here for the free browser demo")
    args = p.parse_args()

    src, out = Path(args.model), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src).eval()
    if not getattr(tok, "is_fast", False):
        raise SystemExit("Need a fast tokenizer (tokenizer.json) for Lambda serving.")

    fp32 = out / "model_fp32.onnx"
    dummy = tok(["export me"], return_tensors="pt")
    torch.onnx.export(
        model, (dummy["input_ids"], dummy["attention_mask"]), str(fp32),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                      "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    final = out / "model.onnx"
    if args.no_quantize:
        fp32.rename(final)
    else:
        quantize_dynamic(str(fp32), str(final), weight_type=QuantType.QInt8)
        fp32_mb = fp32.stat().st_size / 1e6
        fp32.unlink()
        print(f"quantized: {fp32_mb:.1f} MB -> {final.stat().st_size / 1e6:.1f} MB")

    # parity check: ONNX (int8) vs PyTorch (fp32) on a few sentences
    enc = tok(PARITY_TEXTS, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
    with torch.no_grad():
        pt_probs = torch.softmax(model(**enc).logits, -1).numpy()
    sess = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    logits = sess.run(["logits"], {"input_ids": enc["input_ids"].numpy().astype(np.int64),
                                   "attention_mask": enc["attention_mask"].numpy().astype(np.int64)})[0]
    batch_ms = (time.perf_counter() - t0) * 1000
    ox_probs = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    agree = float((pt_probs.argmax(-1) == ox_probs.argmax(-1)).mean())
    max_diff = float(np.abs(pt_probs - ox_probs).max())
    print(f"parity: label agreement={agree:.2%}  max prob diff={max_diff:.4f}  batch of {len(PARITY_TEXTS)} in {batch_ms:.1f} ms")

    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    metrics_file = src / "metrics.json"
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    manifest = {
        "version": args.version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": json.loads(metrics_file.read_text())["base_model"] if metrics_file.exists() else str(src),
        "labels": [id2label[i] for i in range(len(id2label))],
        "max_length": args.max_length,
        "quantized": not args.no_quantize,
        "model_sha256": sha256(final),
        "parity": {"label_agreement": agree, "max_prob_diff": round(max_diff, 4)},
        "metrics": json.loads(metrics_file.read_text()).get("eval") if metrics_file.exists() else None,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # transformers.js layout (free browser demo on GitHub Pages): same int8 ONNX file
    web = Path(args.web_out)
    if web.exists():
        shutil.rmtree(web)
    (web / "onnx").mkdir(parents=True)
    shutil.copy(final, web / "onnx" / "model_quantized.onnx")
    model.config.save_pretrained(web)
    tok.save_pretrained(web)
    for extra in ("vocab.txt", "special_tokens_map.json"):
        (web / extra).unlink(missing_ok=True)   # tokenizer.json is enough for transformers.js
    shutil.copy(out / "manifest.json", web / "manifest.json")
    print(f"web demo model: {web}")

    zpath = out.parent / "model_bundle.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("model.onnx", "tokenizer.json", "manifest.json"):
            z.write(out / f, f)
    print(f"bundle: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")
    if agree < 1.0:
        print("WARNING: quantized model disagrees with PyTorch on some parity sentences; "
              "check accuracy before deploying, or re-export with --no-quantize.")


if __name__ == "__main__":
    main()
