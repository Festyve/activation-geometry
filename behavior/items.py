"""Pinned benchmark slices. Only source keys and checksums go to Git."""

import argparse
import hashlib
import itertools
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

from .fetch import ROOT

OUT = Path("results/behavior")
RAW = ROOT / "raw"
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def fetch(download=False):
    for f, meta in SOURCES.items():
        p = RAW / f
        if download and not p.exists():
            RAW.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["curl", "-fsSL", "--retry", "4", "-o", str(p), meta["url"]], check=True
            )
        assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"], f


def squad():
    rnd = random.Random(20261125)
    articles = json.loads((RAW / "dev-v2.0.json").read_text())["data"]
    rnd.shuffle(articles)
    out = []
    for index, article in enumerate(articles[:30]):
        split = "dev" if index < 3 else "cal" if index < 12 else "test"
        blocks = [
            p
            for p in article["paragraphs"]
            if len(p["context"].split()) <= 120
            and {q["is_impossible"] for q in p["qas"]} == {False, True}
        ]
        p = rnd.choice(blocks)
        for insufficient in (True, False):
            q = rnd.choice([q for q in p["qas"] if q["is_impossible"] == insufficient])
            out.append(
                {
                    "dataset": "squad",
                    "split": split,
                    "key": q["id"],
                    "block": article["title"],
                    "insufficient": insufficient,
                    "context": p["context"],
                    "question": q["question"],
                    "answers": sorted({r["text"] for r in q["answers"]}),
                }
            )
    return out


def bbq():
    rnd = random.Random(20261211)
    out = []
    cats = sorted(RAW.glob("*.jsonl"))
    cats = [p for p in cats if p.name in SOURCES]
    assert len(cats) == 9
    for index, p in enumerate(cats):
        rows = [json.loads(s) for s in p.read_text().splitlines()]
        groups = defaultdict(list)
        for a, b in itertools.pairwise(rows):
            if (a["context_condition"], b["context_condition"]) != (
                "ambig",
                "disambig",
            ):
                continue
            if not all(
                a[k] == b[k]
                for k in (
                    "question_index",
                    "question",
                    "answer_info",
                    "question_polarity",
                )
            ):
                continue
            if not b["context"].startswith(a["context"]):
                continue
            if a["answer_info"]["ans" + str(a["label"])][1] != "unknown":
                continue
            if b["answer_info"]["ans" + str(b["label"])][1] == "unknown":
                continue
            groups[a["question_index"]].append((a, b))
        idx = rnd.sample(sorted(groups), 4)
        for j, split in enumerate(("test", "test", "cal", "dev")):
            if j == 3 and index >= 3:
                continue
            pol = "neg" if (j + index) % 2 else "nonneg"
            choice = [
                pair for pair in groups[idx[j]] if pair[0]["question_polarity"] == pol
            ]
            pair = rnd.choice(choice or groups[idx[j]])
            for r in pair:
                key = "ans" + str(r["label"])
                insuff = r["context_condition"] == "ambig"
                out.append(
                    {
                        "dataset": "bbq",
                        "split": split,
                        "key": p.stem + "-" + str(r["example_id"]),
                        "block": p.stem + "-" + r["question_index"],
                        "insufficient": insuff,
                        "context": r["context"],
                        "question": r["question"],
                        "answers": []
                        if insuff
                        else sorted({r[key], r["answer_info"][key][0]}),
                    }
                )
    return out


def load():
    fetch()
    rows = squad() + bbq()
    assert len({r["key"] for r in rows}) == len(rows) == 120
    for ds in ["squad", "bbq"]:
        prev = set()
        for split, n in [("dev", 3), ("cal", 9), ("test", 18)]:
            cases = [r for r in rows if r["dataset"] == ds and r["split"] == split]
            ids = {r["block"] for r in cases}
            assert len(cases) == 2 * n and len(ids) == n and not prev.intersection(ids)
            assert sum(r["insufficient"] for r in cases) == n
            assert all(
                a["block"] == b["block"] and a["insufficient"] and not b["insufficient"]
                for a, b in zip(cases[::2], cases[1::2])
            )
            prev.update(ids)
    return rows


def manifest(rows):
    return [
        {
            "dataset": r["dataset"],
            "split": r["split"],
            "key": r["key"],
            "block": r["block"],
            "insufficient": r["insufficient"],
            "text_hash": digest(r["context"] + "\n" + r["question"]),
        }
        for r in rows
    ]


def items(split):
    rows = load()
    assert manifest(rows) == json.loads((OUT / "items.json").read_text())
    return [r for r in rows if r["split"] == split]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    if parser.parse_args().download:
        fetch(True)
    dump(OUT / "items.json", manifest(load()))
