"""Exploratory checks after the primary measurements. No new model fitting."""

import argparse
import csv

import numpy as np

from .analyze import (
    DRAWS,
    MODELS,
    SETS,
    K,
    effects,
    labels,
    limits,
    number,
    public_data,
    read,
    rho,
    signed_review,
)
from .items import OUT, ROOT, digest, dump
from .run import arms, settings
from .score import rate


def prepare(name):
    f = read(name + "-forecast.json")
    lib = read(name + "-library.json")
    m = np.load(ROOT / (name + "-instruction.npy"))[1:]
    p = (
        m
        / np.linalg.norm(m, axis=-1, keepdims=True)
        * np.float32(lib["reference"])
        * settings()["partner"]
    )
    blocks = {}
    for ds in SETS:
        features = []
        for key in labels(read("items.json"), ds, "cal"):
            with np.load(ROOT / (name + "-probes") / (key + ".npz")) as z:
                features.append(z["hidden"])
        contrast = np.stack(features[::2]) - np.stack(features[1::2])
        assert np.allclose(p @ contrast.mean(0), f["probes"][ds]["hidden"], atol=2e-4)
        blocks[ds] = (contrast @ p.T).tolist()
    with (ROOT / (name + "-replies.csv")).open() as fp:
        data = list(csv.DictReader(fp))
    obs = read(name + "-observations.json")
    prefix = []
    for i, x in enumerate(data):
        r = obs["rows"][i // 34]
        s = x["response"]
        assert digest(s) == r["generations"][i % 34]["sha256"]
        assert x["key"] == r["key"] and x["arm"] == arms()[i % 34]
        prefix.append([rate(" ".join(s.split()[:k])) for k in (8, 16, 24)])
    dump(
        OUT / (name + "-sensitivity.json"),
        {
            "hidden_by_block": blocks,
            "prefix_words": [8, 16, 24],
            "prefix_flags": prefix,
        },
    )


def fit_summary(x):
    return {"interval": limits(x, [0.025, 0.975]), "defined": int(np.isfinite(x).sum())}


def calibration_bootstrap(blocks, text, cosine):
    # Same sampled axes, prompts and held-out outcomes for all methods.
    # Resample each nine-block calibration set independently.
    rng = np.random.default_rng(71639)
    outcomes = effects(text["disclaimer"])
    paired = (outcomes[::2] + outcomes[1::2]) / 2
    w = rng.multinomial(18, [1 / 18] * 18, size=DRAWS)
    y = w @ paired / 18
    ix = rng.integers(0, K, (DRAWS, K))
    target = np.take_along_axis(y, ix, axis=1)
    cos = rho(cosine[ix], target)
    measures = {}
    for method, data in blocks.items():
        v = rng.multinomial(9, [1 / 9] * 9, size=DRAWS)
        p = np.take_along_axis(v @ data / 9, ix, axis=1)
        corr = rho(p, target)
        measures[method] = fit_summary(corr)
        measures[method + "_vs_cosine"] = fit_summary(corr - cos)
    return measures


def review(f, change):
    if change.sum() == 0:
        return None
    return number(signed_review(f[None], change.sum(0)[None])[0])


def analyze(name, ds):
    s = read(name + "-sensitivity.json")
    p, _, txt = public_data(name, ds)
    other = SETS[1 - SETS.index(ds)]
    g, _, _ = public_data(name, other)
    blocks = {
        k: np.array(s["hidden_by_block"][d])
        for k, d in (("same", ds), ("cross", other))
    }
    for k, f in zip(["same", "cross"], [p, g], strict=True):
        assert np.allclose(blocks[k].mean(0), f["hidden"], atol=2e-4)
    predictors = {
        "hidden": p["hidden"],
        "cross_hidden": g["hidden"],
        "cosine": p["cosine"],
        "code_average": p["both"].mean(0),
        "final": p["final"],
    }
    d = txt["disclaimer"]
    r = txt["reference_in_reply"][1::2]
    valid = (~txt["cap"][:, 2::2]) & (~txt["cap"][:, 3::2])
    # Practical extra outcome on supported items, opposite sign from losses
    # on unsupported items. Negative reference effects mean more missing spans.
    gains = (1 - d[1::2, 1:2]) * d[1::2, 2:]
    missing = r[:, 1:2] * (1 - r[:, 2:])
    lost = d[::2, 1:2] * (1 - d[::2, 2:])
    cases = {
        "overall": effects(d).mean(0),
        "insufficient": effects(d[::2]).mean(0),
        "sufficient": effects(d[1::2]).mean(0),
        "missing_reference": -effects(r).mean(0),
        "finished": np.where(valid, effects(d), 0).sum(0) / valid.sum(0),
    }
    a = np.array(s["prefix_flags"]).reshape(72, 34, 3)
    idx = [
        i
        for i, r in enumerate(read(name + "-observations.json")["rows"])
        if r["dataset"] == ds
    ]
    for j, n in enumerate(s["prefix_words"]):
        cases[f"words{n}"] = effects(a[idx, :, j]).mean(0)
    corr = {
        k: {m: number(rho(x, y)) for m, x in predictors.items()}
        for k, y in cases.items()
    }
    dev = {"decisiveness", "evidence", "brevity", "voice"}
    keep = [i for i, x in enumerate(arms()[2::2]) if x[:-1] not in dev]
    corr["excluding_development_axes"] = {
        m: number(rho(x[keep], cases["overall"][keep])) for m, x in predictors.items()
    }
    extra = {}
    for label, event, sign in [
        ("lost_marker", lost, 1),
        ("added_marker", gains, -1),
        ("lost_reference", missing, -1),
    ]:
        extra[label] = {
            "changes": int(event.sum()),
            "distinct_questions": int((event.sum(1) > 0).sum()),
            "review": {m: review(sign * f, event) for m, f in predictors.items()},
        }
    return {
        "correlations": corr,
        "calibration_bootstrap": calibration_bootstrap(blocks, txt, p["cosine"]),
        "counts_by_axis": {k: v.tolist() for k, v in cases.items()},
        "events": extra,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    out = {}
    for name in MODELS:
        if args.prepare:
            prepare(name)
        for ds in SETS:
            out[name + "-" + ds] = analyze(name, ds)
    dump(OUT / "stress.json", out)
