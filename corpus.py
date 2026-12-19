"""Deterministically sample passages. Save source digests and indices only."""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(os.environ.get("ROOTDIR", "weights"))
DATA = ROOT / "corpora"
BOOKS = [1342, 2701, 84, 11, 1661, 98, 1260, 5200]
WT = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
sources = {
    s + ".parquet": WT + s + "-00000-of-00001.parquet" for s in ("validation", "test")
}
sources.update(
    {f"pg{n}.txt": f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt" for n in BOOKS}
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wiki(split):
    import pyarrow.parquet as pq

    seq = []
    for t in pq.read_table(DATA / (split + ".parquet"))["text"].to_pylist():
        t = t.strip()
        if re.match(r"^= [^=].* =$", t):
            seq.append([])
        elif t and not t.startswith("=") and seq:
            seq[-1].extend(t.split())
    return seq


def draw():
    rng = np.random.default_rng(982643)
    samples = []
    meta = []

    def keep(words, end, part, doc):
        # No titles, switch headers, raw strings or vocabulary rows in the manifest.
        text = " ".join(words[end - 48 : end])
        nxt = " " + words[end]
        samples.append((text, nxt))
        meta.append(
            dict(
                split=part,
                source=int(doc),
                word_end=int(end),
                sha256=hashlib.sha256((text + nxt).encode()).hexdigest(),
            )
        )

    for split, k in [("validation", 2), ("test", 1)]:
        articles = wiki(split)
        ix = np.array([i for i, a in enumerate(articles) if len(a) >= 150])
        assert len(ix) >= 48, len(ix)
        for i in rng.choice(ix, 48, replace=False):
            w = articles[i]
            for seg in np.array_split(np.arange(48, len(w) - 1), k):
                keep(w, rng.choice(seg), split, i)
    for n in BOOKS:
        words = (DATA / f"pg{n}.txt").read_text(encoding="utf-8-sig").split()
        for seg in np.array_split(
            np.arange(int(len(words) * 0.12), int(len(words) * 0.9)), 6
        ):
            keep(words, rng.choice(seg), "books", n)
    assert len(samples) == len({r["sha256"] for r in meta}) == 192
    return samples, meta


def tokens(m):
    samples, meta = draw()
    assert meta == json.loads(Path("results/manifest.json").read_text())["samples"]
    tok = Tokenizer.from_file(str(ROOT / m / "tokenizer.json"))
    ids = []
    labels = []
    for x, y in samples:
        a = tok.encode(x, add_special_tokens=False).ids
        b = tok.encode(x + y, add_special_tokens=False).ids
        assert len(a) >= 32 and b[: len(a)] == a
        ids.append(a[-32:])
        labels.append(b[len(a)])
    return np.array(ids), np.array(labels)


if __name__ == "__main__":
    samples, meta = draw()
    data = dict(files={k: digest(DATA / k) for k in sources}, samples=meta)
    target = Path("results/manifest.json")
    if target.exists():
        assert json.loads(target.read_text()) == data
    else:
        target.write_text(json.dumps(data, indent=1))
    for m in ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "SmolLM2-1.7B"]:
        if (ROOT / m / "tokenizer.json").exists():
            print(m, tokens(m)[0].shape)
