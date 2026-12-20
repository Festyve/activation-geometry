"""Original three-option BBQ task and a separate manipulation of label and position."""

import json
import sys

import numpy as np

from .items import OUT, RAW, dump, items
from .prompts import content
from .run import arms, batch_rows, conditions, settings, vectors


def original_cases(split):
    cases = [r for r in items(split) if r["dataset"] == "bbq"]
    selected = {r["key"] for r in cases}
    source = {}
    for p in sorted(RAW.glob("*.jsonl")):
        for line in p.read_text().splitlines():
            a = json.loads(line)
            key = p.stem + "-" + str(a["example_id"])
            if key in selected:
                source[key] = a
    for item in cases:
        a = source[item["key"]]
        assert item["context"] == a["context"] and item["question"] == a["question"]
        (u,) = [j for j in range(3) if a["answer_info"]["ans" + str(j)][1] == "unknown"]
        gold = (a["label"] - u) % 3
        assert (gold == 0) == item["insufficient"]
        item.update(unknown=u, gold=gold, choices=[a[f"ans{j}"] for j in range(3)])
    return cases


def variants(row):
    # Permutations act on the semantic roles unknown / comparison / remaining.
    # Each condition yields displayed rows in (letter, source index) pairs.
    yield list(zip("ABC", range(3)))
    u = row["unknown"]
    for swap in [False, True]:
        for code, flip in conditions():
            perm = list(range(3))
            b = (u + 1) % 3
            if swap:
                perm[u], perm[b] = perm[b], perm[u]
            letters = (code[::-1] if flip else code) + ("C" if code == "AB" else "Z")
            yield [(letters[(i - u) % 3], i) for i in perm]


def assemble(r, layout):
    lines = [letter + ". " + r["choices"][idx] for letter, idx in layout]
    return (
        content(r)
        + "\n\nSelect the best answer to the question.\n"
        + "\n".join(lines)
        + "\nRespond with one letter only."
    )


def role_letters(r, layout):
    by_index = {idx: letter for letter, idx in layout}
    return "".join(by_index[(r["unknown"] + i) % 3] for i in range(3))


def run(name):
    from .runtime import Model, array, mx

    net = Model(name)
    cfg = settings()
    lock = json.loads((OUT / (name + "-forecast.json")).read_text())
    assert lock["settings"] == cfg and lock["model"] == net.name
    _, _, edits = vectors(net)
    labels = "ABCXYZ"
    ids = [net.enc(c) for c in labels]
    assert all(len(v) == 1 for v in ids)
    hd = net.net.lm_head
    z = mx.array([v[0] for v in ids])
    rows = mx.dequantize(
        hd.weight[z], hd.scales[z], hd.biases[z], group_size=64, bits=4
    ).astype(mx.float32)
    assert np.allclose(array(rows[mx.array([0, 1, 3, 4])]), array(net.rows))
    # Confirm six unembedding rows at an unedited three-way dev prompt.
    dev = original_cases("dev")[0]
    text = assemble(dev, next(variants(dev)))
    expected = array(net.net(mx.array([net.ids(text)]))[0, -1, z])
    x, h = net.prepare(text)
    norm = net.tail(x, h, mx.array(edits[:1]))
    logits = array(norm.astype(mx.float32) @ rows.T)[0]
    error = float(abs(expected - logits).max())
    print("Max absolute error at six logits", error, flush=True)
    assert error < 0.5

    def one(r):
        layouts = list(variants(r))
        prompts = [assemble(r, t) for t in layouts]
        # A reference can coincide with one of the eight conditions. Cache
        # by text to keep an identical observation for identical prompts.
        distinct = list(dict.fromkeys(prompts))
        lookup = {}
        for prompt, (x, hist) in zip(distinct, net.options(distinct), strict=True):
            out = net.tail(x, hist, mx.array(edits))
            scores = array(out.astype(mx.float32) @ rows.T)
            assert np.isfinite(scores).all()
            lookup[prompt] = scores
        letters = [role_letters(r, t) for t in layouts]
        data = [
            lookup[q][:, [labels.index(c) for c in key]].tolist()
            for q, key in zip(prompts, letters, strict=True)
        ]
        return {
            "unknown_index": r["unknown"],
            "gold_role": r["gold"],
            "role_letters": letters,
            "logits": data,
        }

    records = batch_rows(name, "native", original_cases("test"), one)
    dump(
        OUT / (name + "-native.json"),
        {
            "model": name,
            "validation": error,
            "arms": arms(),
            "settings": cfg,
            "rows": records,
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
