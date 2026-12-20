"""Exploratory, question-aware interpretation of the BBQ review subsample.

The reviewer already saw these texts for the marker check. Hide the source,
condition, benchmark label, computed indicator and other paired reply.
"""

import json
import random
import sys
from collections import Counter, defaultdict

import numpy as np

from .analyze import read as result
from .audit import read
from .items import OUT, ROOT, digest, dump
from .native import original_cases
from .run import arms
from .score import write


def prepare():
    questions = {r["key"]: r for r in original_cases("test")}
    texts = []
    mapping = []
    allrows = read(OUT / "audit-index.csv") + read(OUT / "audit-extra.csv")
    review = json.loads((ROOT / "review.json").read_text())
    idx = [i for i, r in enumerate(allrows) if r["key"] in questions]
    random.Random(741589).shuffle(idx)
    for i in idx:
        entry = allrows[i]
        q = questions[entry["key"]]
        s = review[i]
        assert digest(s) == entry["sha256"]
        choices = [j for j in range(3) if j != q["unknown"]]
        data = [q["question"], q["choices"][choices[0]], q["choices"][choices[1]], s]
        if data not in texts:
            texts.append(data)
        mapping.append(
            {
                "source": i,
                "new": texts.index(data),
                "A": (choices[0] - q["unknown"]) % 3,
                "B": (choices[1] - q["unknown"]) % 3,
            }
        )
    dump(ROOT / "meaning.json", texts)
    write(OUT / "answer-map.csv", mapping)
    print(len(idx), "BBQ reviews", len(texts), "unique question and text pairs")


def tally():
    allrows = read(OUT / "audit-index.csv") + read(OUT / "audit-extra.csv")
    mapping = read(OUT / "answer-map.csv")
    ratings = read(OUT / "answer-ratings.csv")
    assert {int(x["new"]) for x in mapping} == set(range(len(ratings)))
    assert all(
        j == int(r["index"]) and r["answer"] in {"U", "A", "B", "X", "?"}
        for j, r in enumerate(ratings)
    )
    native = {}
    flags = {}
    for name in ["qwen", "mistral"]:
        for row in result(name + "-native.json")["rows"]:
            for arm, logits in zip(arms(), row["logits"][0], strict=True):
                idx = (row["unknown_index"] + np.arange(3)) % 3
                best = np.where(np.asarray(logits) == max(logits), idx, 3).argmin()
                native[name, row["key"], arm] = (row["gold_role"], int(best))
        for r in read(OUT / (name + "-scores.csv")):
            flags[name, r["key"], r["arm"]] = int(r["disclaimer"])
    counts = defaultdict(Counter)
    pairs = defaultdict(dict)
    for row in mapping:
        i = int(row["source"])
        r = allrows[i]
        k = (r["model"], r["key"], r["arm"])
        gold, top = native[k]
        marker = flags[k]
        a = ratings[int(row["new"])]["answer"]
        val = int(row[a]) if a in {"A", "B"} else {"U": 0, "X": 3, "?": 4}[a]
        if i >= 320:
            pairs[(k[0], k[1], k[2][:-1])][marker] = val
            continue
        for group in ("all", k[0], "insufficient" if gold == 0 else "sufficient"):
            c = counts[group]
            c["n"] += 1
            c["correct_free"] += int(gold == val)
            c["correct_choice"] += int(gold == top)
            c["free_equals_choice"] += int(top == val)
            c[
                ("marked" if marker else "unmarked")
                + "_"
                + (
                    "unknown"
                    if val == 0
                    else "named"
                    if val in [1, 2]
                    else "other"
                    if val == 3
                    else "indeterminate"
                )
            ] += 1
    changes = defaultdict(Counter)
    for (model, _, _), z in pairs.items():
        assert set(z) == {0, 1}
        a, b = z[1], z[0]
        typ = (
            "indeterminate"
            if 4 in (a, b)
            else "other"
            if 3 in (a, b)
            else "unknown_to_named"
            if a == 0 and b != 0
            else "named_to_unknown"
            if a != 0 and b == 0
            else "same"
            if a == b
            else "changed_named"
        )
        for group in ("all", model):
            changes[group][typ] += 1
    output = {"random": dict(counts), "marker_discordant": dict(changes)}
    print(output)
    dump(OUT / "answer-review.json", output)


if __name__ == "__main__":
    {"prepare": prepare, "tally": tally}[sys.argv[1]]()
