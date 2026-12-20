"""Fetch and verify the public MLX conversions. No remote Python code."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("BROOT", "weights/behavior"))
MODELS = json.loads(Path(__file__).with_name("models.json").read_text())


def verify(p, info):
    assert p.stat().st_size == info["size"], p
    if len(info["hash"]) == 64:
        with p.open("rb") as f:
            check = hashlib.file_digest(f, "sha256").hexdigest()
    else:
        check = hashlib.sha1(
            f"blob {info['size']}\0".encode() + p.read_bytes()
        ).hexdigest()
    if check != info["hash"]:
        raise ValueError("Digest mismatch for " + str(p))


def get(name, weights):
    meta = MODELS[name]
    root = ROOT / name
    root.mkdir(exist_ok=True, parents=True)
    for f, info in meta["files"].items():
        if (f == "model.safetensors") != weights:
            continue
        p = root / f
        if not p.exists():
            tmp = p.with_suffix(p.suffix + ".part")
            url = (
                f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}/{f}"
            )
            print("Fetching", name, f, flush=True)
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "25",
                    "--speed-limit",
                    "2048",
                    "--speed-time",
                    "90",
                    "--retry",
                    "6",
                    "--retry-all-errors",
                    "-C",
                    "-",
                    "-o",
                    str(tmp),
                    url,
                ],
                check=True,
            )
            verify(tmp, info)
            tmp.rename(p)
        else:
            verify(p, info)
        print("Verified", name, f, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=list(MODELS))
    args = parser.parse_args()
    for weights in [False, True]:
        for key in args.models:
            get(key, weights)
