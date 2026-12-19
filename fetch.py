"""Download only pinned public data and model weights. Verify SHA-256 for every file."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from corpus import DATA, ROOT, sources


def digest(file):
    with file.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def fetch(url, path, expected, download):
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(tmp),
                url,
            ],
            check=True,
        )
        if digest(tmp) != expected:
            raise ValueError("Digest mismatch at " + url)
        tmp.rename(path)
    if not path.exists():
        raise FileNotFoundError(f"Use --download to fetch {path.name}")
    if digest(path) != expected:
        raise ValueError("Digest mismatch at " + str(path))
    print("Verified", path.name, flush=True)


def main():
    config = json.loads(Path("results/weights.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--model",
        action="append",
        choices=list(config),
        help="repeat to select multiple models",
    )
    args = parser.parse_args()
    manifest = json.loads(Path("results/manifest.json").read_text())
    for name, url in sources.items():
        fetch(url, DATA / name, manifest["files"][name], args.download)
    extra = json.loads(Path("results/replication-samples.json").read_text())
    fetch(extra["source"], DATA / "train.parquet", extra["sha256"], args.download)
    for model in args.model or config:
        spec = config[model]
        for name, sha in spec["files"].items():
            url = "https://huggingface.co/{}/resolve/{}/{}".format(
                spec["repo"], spec["revision"], name
            )
            fetch(url, ROOT / model / name, sha, args.download)


if __name__ == "__main__":
    main()
