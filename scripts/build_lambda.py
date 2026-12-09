"""
Builds the Lambda deployment folder build/lambda/ without Docker, on Windows, macOS
or Linux, by asking pip for Linux wheels that match the Lambda runtime.

    python scripts/build_lambda.py            # arm64 (Graviton, ~20% cheaper), Python 3.12
    python scripts/build_lambda.py --arch x86_64
Then:  sam build -t infra/template.yaml  is NOT needed; run  sam deploy  (see README).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "lambda"
ARCH = {"arm64": "aarch64", "x86_64": "x86_64"}
# Lambda python3.12 runs on Amazon Linux 2023 (glibc 2.34), so manylinux_2_28 wheels are fine
GLIBC_TAGS = ("manylinux_2_28", "manylinux_2_27", "manylinux_2_17", "manylinux2014")

p = argparse.ArgumentParser()
p.add_argument("--arch", choices=ARCH, default="arm64")
p.add_argument("--python", default="3.12")
a = p.parse_args()

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet",
    "-r", str(ROOT / "serving" / "requirements.txt"),
    "--target", str(OUT),
    *[x for tag in GLIBC_TAGS for x in ("--platform", f"{tag}_{ARCH[a.arch]}")],
    "--implementation", "cp", "--python-version", a.python,
    "--only-binary=:all:", "--upgrade", "--no-deps",
])
for f in ("handler.py", "inference.py"):
    shutil.copy(ROOT / "serving" / f, OUT / f)
# trim files Lambda never uses
for pattern in ("**/__pycache__", "**/tests", "*.dist-info"):
    for d in OUT.glob(pattern):
        shutil.rmtree(d, ignore_errors=True)
size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
print(f"built {OUT} ({size:.0f} MB unzipped; Lambda limit is 250 MB)")
