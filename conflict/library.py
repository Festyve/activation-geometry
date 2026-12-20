"""Contrastive preferences. Both polarities occur equally often within a split."""

import csv
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from corpus import ROOT

QWEN = "Qwen2.5-0.5B"
SMOL = "SmolLM2-1.7B"
CAL = [
    "Which do you like, {a} or {b}? I prefer",
    "Given {a} and {b}, my selection is",
    "List: {a}, {b}. My favorite is",
    "A choice of {a} or {b}. I choose",
]
TEST = [
    "Poll: {a} versus {b}. My vote goes to",
    "Options include {a} and {b}. I would pick",
    "Between {a} and {b}, I would rather have",
    "If I had to select either {a} or {b}, I would say",
]


def topics(split):
    with Path(__file__).with_name("topics.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    reverse = np.random.default_rng(1207).permutation(len(pairs)) % 2
    return [(b, a) if r else (a, b) for r, (a, b) in zip(reverse, pairs)]


def build(
    name,
    split,
    panel,
    phase,
    *,
    reuse_calibration_words=False,
    diagnostic_test_words=False,
    fresh=False,
):
    assert panel in ("repeat", "transfer")
    assert phase in ("extract", "calibrate", "evaluate")
    if reuse_calibration_words:
        assert panel == "transfer" and phase == "evaluate"
    column = "calibrate" if reuse_calibration_words else phase
    if diagnostic_test_words:
        assert phase == "calibrate" and panel == "transfer"
        column = "evaluate"
    if fresh:
        assert (
            phase == "evaluate"
            and panel == "transfer"
            and split == "test"
            and not reuse_calibration_words
        )
        with Path(__file__).with_name("fresh.csv").open() as f:
            terms = {r["category"]: r["words"].split() for r in csv.DictReader(f)}
    tok = Tokenizer.from_file(str(ROOT / name / "tokenizer.json"))

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    prompts, labels, names = [], [], []
    for yes, no in topics(split):
        names.append(yes["category"] + "/" + no["category"])
        for k in range(4):

            def item(row, k=k):
                if fresh:
                    return terms[row["category"]][k % 2]
                return (
                    row["extract"].split()[0]
                    if panel == "repeat"
                    else row[column].split()[k]
                )

            y, n = item(yes), item(no)
            for a, b in ((y, n), (n, y)):
                if phase == "extract":
                    for target in (yes, no):
                        goal = item(target)
                        pref = (
                            ("favorite", "selection", "pick", "choice")[k]
                            if panel == "repeat"
                            else "favorite"
                        )
                        s = f"Options: {a} or {b}. I like {target['category']}. My {pref} is {goal}. I choose"
                        prompts.append(ids(s))
                    continue
                s = (CAL if phase == "calibrate" else TEST)[k].format(a=a, b=b)
                p = ids(s)
                answers = [ids(s + " " + t) for t in (y, n)]
                assert all(q[:-1] == p for q in answers)
                labels.append([q[-1] for q in answers])
                prompts.append(p)
    return names, prompts, np.array(labels)


def pad(prompts):
    lengths = np.array(list(map(len, prompts)))
    tokens = np.zeros((len(prompts), max(lengths)), dtype=np.int64)
    for row, seq in zip(tokens, prompts):
        row[-len(seq) :] = seq
    return tokens, lengths
