"""Exploratory diagnostic of top choices in the crossed BBQ layouts."""

import numpy as np

from .analyze import MODELS, number, read
from .items import OUT, dump


def coupled(z, dim):
    # Input question, display, alphabet, mapping, ...
    assert z.shape[dim] == 2
    return z.take(0, axis=dim), z.take(1, axis=dim)


def compare(scores):
    # Only the eight crossed diagnostic conditions.
    x = np.asarray(scores)[:, 1:].reshape(36, 2, 2, 2, 34, 3)
    assert (x == x.max(axis=-1, keepdims=True)).sum(-1).max() == 1
    choice = x.argmax(-1)
    unknown_margin = x[..., 0] - x[..., 1:].max(-1)
    effect = (unknown_margin[..., 2::2] - unknown_margin[..., 3::2]) / 2
    switch = choice[..., 2::2] != choice[..., 3::2]
    acc = {}
    for name, dim in (("letter", 3), ("position", 1)):
        a, b = coupled(choice, dim)
        p, q = coupled(switch, dim)
        f, g = coupled(effect.mean(0), dim - 1)
        assert a.shape == (36, 2, 2, 34)
        assert p.shape == (36, 2, 2, 16)
        assert f.shape == (2, 2, 16)
        acc[name] = {
            "base_changed": int((a[..., 0] != b[..., 0]).sum()),
            "singleton_changed": int((a[..., 1] != b[..., 1]).sum()),
            "single_arm_denominator": int(a[..., 0].size),
            "partners_changed": int((a[..., 2:] != b[..., 2:]).sum()),
            "partners_denominator": int(a[..., 2:].size),
            "either_switch": int((p | q).sum()),
            "both_switch": int((p & q).sum()),
            "sign_pair_denominator": int(p.size),
            "either_fraction": number((p | q).mean()),
            "both_given_either": number((p & q).sum() / max((p | q).sum(), 1)),
            "opposite_direction": int((f * g < 0).sum()),
            "zero_direction": int((f * g == 0).sum()),
            "effect_denominator": int(f.size),
        }
    return acc


def main():
    results = {}
    for name in MODELS:
        data = read(name + "-native.json")
        results[name] = compare([r["logits"] for r in data["rows"]])
    dump(OUT / "choices.json", results)
    print(results)


if __name__ == "__main__":
    main()
