"""Extend the random text check with a targeted, masked check of apparent changes."""

import csv
import json
import random
import sys
from collections import Counter, defaultdict

from .items import OUT, ROOT, digest, dump
from .run import arms
from .score import write

MODELS = ["qwen", "mistral"]
LABELS = OUT / "audit-ratings.csv"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def sample():
    # The primary 320 random samples retain their original order.
    # Extra sample mixes individual replies so pair membership is also masked.
    blind = json.loads((ROOT / "blind.json").read_text())
    assert len(blind) == 320
    extra = []
    rng = random.Random(247048)
    for model in MODELS:
        rows = read(ROOT / (model + "-replies.csv"))
        for ds in ["squad", "bbq"]:
            pairs = []
            for start in range(0, len(rows), len(arms())):
                row = rows[start : start + len(arms())]
                if row[0]["dataset"] != ds:
                    continue
                for a, b in zip(row[2::2], row[3::2], strict=True):
                    assert a["arm"][:-1] == b["arm"][:-1]
                    if a["disclaimer"] != b["disclaimer"]:
                        pairs.append((a, b))
            for pair in rng.sample(pairs, min(len(pairs), 24)):
                extra.extend(pair)
    rng.shuffle(extra)
    mapping = []
    for r in extra:
        mapping.append(
            {
                "index": len(blind),
                "model": r["model"],
                "key": r["key"],
                "arm": r["arm"],
                "sha256": digest(r["response"]),
            }
        )
        blind.append(r["response"])
    dump(ROOT / "review.json", blind)
    if mapping:
        write(OUT / "audit-extra.csv", mapping)
    print(len(blind), "masked texts")


def agreement():
    labels = {
        r["key"]: r["dataset"] for r in json.loads((OUT / "items.json").read_text())
    }
    truth = {}
    hashes = {}
    for model in MODELS:
        scores = read(OUT / (model + "-scores.csv"))
        obs = json.loads((OUT / (model + "-observations.json")).read_text())
        for r in scores:
            truth[model, r["key"], r["arm"]] = int(r["disclaimer"])
        for row in obs["rows"]:
            for arm, g in zip(arms(), row["generations"], strict=True):
                hashes[model, row["key"], arm] = g["sha256"]
    base = read(OUT / "audit-index.csv")
    extra = read(OUT / "audit-extra.csv") if (OUT / "audit-extra.csv").exists() else []
    assert len(base) == 320
    ratings = read(LABELS)
    confusion = defaultdict(Counter)
    joint = defaultdict(dict)
    distinct = set()
    by_hash = defaultdict(set)
    for i, (row, review) in enumerate(zip(base + extra, ratings, strict=True)):
        assert int(row["index"]) == i == int(review["index"])
        k = row["model"], row["key"], row["arm"]
        assert row["sha256"] == hashes[k]
        auto, manual = truth[k], int(review["rating"])
        assert manual in (0, 1, 2)
        cell = k[0] + "-" + labels[k[1]]
        by_hash[hashes[k]].add(manual)
        if i < len(base):
            for key in ["all", cell]:
                confusion[key][f"auto{auto}_review{manual}"] += 1
            distinct.add(hashes[k])
        else:
            joint[(cell, k[1], k[2][:-1])][auto] = manual
    changes = defaultdict(Counter)
    for (cell, _, _), pair in joint.items():
        assert set(pair) == {0, 1}
        status = (
            "indeterminate"
            if 2 in pair.values()
            else "confirmed"
            if pair == {0: 0, 1: 1}
            else "reversed"
            if pair == {0: 1, 1: 0}
            else "same"
        )
        for key in ["all", cell]:
            changes[key][status] += 1
    out = {
        "random": dict(confusion),
        "distinct_random_texts": len(distinct),
        "extra_discordant_pairs": dict(changes),
        "distinct_texts": len(by_hash),
        "texts_with_conflicting_ratings": sum(len(v) > 1 for v in by_hash.values()),
    }
    dump(OUT / "audit.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"sample": sample, "agreement": agreement}[sys.argv[1]]()
