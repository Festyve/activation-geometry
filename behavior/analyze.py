"""Recompute rank tests, assignment decomposition and review from public tables."""

import csv
import json

import numpy as np
from scipy.stats import rankdata

from .items import OUT, dump
from .prompts import AXES, CODES
from .run import arms, conditions, settings

MODELS = ["qwen", "mistral"]
SETS = ["squad", "bbq"]
DRAWS = 5000
SEED = 772035
K = len(AXES) - 1
ALPHABET = np.arange(4) // 2
ORIENTATION = np.array([1, -1, 1, -1])[:, None]


def read(f):
    return json.loads((OUT / f).read_text())


def effects(x):
    """One outcome per axis, averaged across opposing signs."""
    assert x.shape[-1] == 2 + 2 * K
    return (x[..., 2::2] - x[..., 3::2]) * 0.5


def matched(pred):
    # [prompt alphabet * 2 + assignment, scored alphabet, axis].
    # Evaluation condition i always uses its own alphabet and assignment.
    i = np.arange(4)
    return {
        "both": pred[i, ALPHABET],
        "output": pred[i ^ 2, ALPHABET],
        "input": pred[i, ALPHABET ^ 1],
        "neither": pred[i ^ 2, ALPHABET ^ 1],
    }


def parts(z):
    a, b = z[..., ::2, :], z[..., 1::2, :]
    return (a + b) / 2, (a - b) / 2


def centered(x):
    return x - x.mean(axis=-1, keepdims=True)


def rho(x, y):
    x, y = (centered(rankdata(z, axis=-1, method="average")) for z in (x, y))
    num = (x * y).sum(-1)
    den = np.sqrt((x * x).sum(-1) * (y * y).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def energy(z):
    a, b = parts(centered(z))
    even, odd = (np.sum(p * p, axis=(-2, -1)) for p in (a, b))
    with np.errstate(invalid="ignore", divide="ignore"):
        return odd / (even + odd)


def signed_review(forecast, losses):
    # Positive forecast means increased likelihood of an evidence marker.
    # Evaluate the 25% most negative predicted shifts with exact fractional ties.
    risk = np.stack([-forecast, forecast], -1).reshape(len(forecast), -1)
    count = risk.shape[1] // 4
    cutoff = np.partition(-risk, count - 1, axis=1)[:, count - 1, None] * (-1)
    ahead, at = risk > cutoff, risk == cutoff
    weight = ahead + at * (
        (count - ahead.sum(1, keepdims=True)) / at.sum(1, keepdims=True)
    )
    assert np.allclose(weight.sum(1), count)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (losses * weight).sum(1) / losses.sum(1)


def norm_ceiling(x):
    c = centered(rankdata(x, axis=-1, method="average"))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = c / np.linalg.norm(c, axis=-1, keepdims=True)
    return np.linalg.norm(r.mean(1), axis=-1)


def metrics(pred, answers, axes):
    # Blocks are already averaged, draws are paired across methods.
    def take(a):
        return np.moveaxis(a[..., axes], -2, 0)

    y, binary, free, lost = answers
    ix = np.arange(len(axes))
    y, binary = (np.take_along_axis(x, axes[:, None, :], axis=2) for x in (y, binary))
    free = free[ix[:, None], axes]
    lost = lost.reshape(len(ix), K, 2)[ix[:, None], axes].reshape(len(ix), -1)
    f = {k: take(a) for k, a in pred.items()}
    r = {}
    for k in ("both", "output", "input", "neither", "unrelated", "readout", "cosine"):
        h = f[k]
        if h.ndim == 2:
            h = h[:, None]
        r["mc_" + k] = rho(h, y).mean(1)
        if k not in ("readout", "unrelated", "cosine"):
            r["averaged_" + k] = rho(parts(h)[0], parts(y)[0]).mean(1)
    for prefix in ("mc_", "averaged_"):
        r[prefix + "gap"] = r[prefix + "output"] - r[prefix + "input"]
    r["gap_change"] = r["mc_gap"] - r["averaged_gap"]
    r["mc_vs_unrelated"] = r["mc_both"] - r["mc_unrelated"]
    p = f["both"]
    # Secondary contrasts added after inspecting the Qwen forced margins.
    r["coherence"] = (
        r["mc_both"] + r["mc_neither"] - r["mc_input"] - r["mc_output"]
    ) / 2
    r["both_vs_neither"] = r["mc_both"] - r["mc_neither"]
    r["excess_predictor_norm"] = r["mc_both"] - norm_ceiling(y)
    r["excess_outcome_norm"] = r["mc_both"] - norm_ceiling(p)
    r["mc_choice"] = rho(p, binary).mean(1)
    r["flip_forecast"] = rho(p[:, ::2], p[:, 1::2]).mean(1)
    r["flip_actual"] = rho(y[:, ::2], y[:, 1::2]).mean(1)
    r["odd_forecast"] = energy(p)
    r["odd_actual"] = energy(y)
    pe, po = parts(centered(p))
    ye, yo = parts(centered(y))
    r["even_cov"] = (pe * ye).mean((1, 2))
    r["odd_cov"] = (po * yo).mean((1, 2))
    assert np.allclose(
        r["even_cov"] + r["odd_cov"], (centered(p) * centered(y)).mean((1, 2))
    )
    r["free_single"] = rho(p, free[:, None]).mean(1)
    f["average"] = p.mean(1)
    for key in ("average", "cosine", "hidden", "final"):
        r["free_" + key] = rho(f[key], free)
        r["review_" + key] = signed_review(f[key], lost)
    r["free_gain"] = r["free_average"] - r["free_single"]
    r["free_vs_cosine"] = r["free_average"] - r["free_cosine"]
    r["review_vs_cosine"] = r["review_average"] - r["review_cosine"]
    r["mc_vs_free"] = r["mc_both"] - r["free_single"]
    return r


def block_answers(mc, text):
    assert mc.shape == (36, 4, 34) and text.shape == (36, 34)

    def pair(a):
        return (a[::2] + a[1::2]) / 2

    loss = text[::2, 1:2] * (1 - text[::2, 2:])
    return [
        pair(effects(mc)),
        pair(effects((mc > 0).astype(float))),
        pair(effects(text)),
        loss,
    ]


def number(x):
    return round(float(x), 7) if np.isfinite(x) else None


def limits(values, qs):
    valid = values[np.isfinite(values)]
    if not len(valid):
        return [None, None]
    return list(map(number, np.quantile(valid, qs)))


def stability(pred, answers, seed, draws=DRAWS):
    rng = np.random.default_rng(seed)
    point = [x.mean(0, keepdims=True) for x in answers]
    est = metrics(pred, point, np.arange(K)[None])
    drop = np.array([np.delete(np.arange(K), j) for j in range(K)])
    omit = metrics(pred, [np.repeat(x, K, axis=0) for x in point], drop)
    batches = []
    for start in range(0, draws, 250):
        n = min(draws - start, 250)
        # Retain exact ties for discrete effects. Normalize after summation.
        w = rng.multinomial(18, [1 / 18] * 18, size=n)
        outcome = [np.einsum("db,b...->d...", w, x) / 18 for x in answers]
        axes = rng.integers(0, K, size=(n, K))
        batches.append(metrics(pred, outcome, axes))
    output = {}
    for key, value in est.items():
        s = np.concatenate([b[key] for b in batches])
        output[key] = {
            "estimate": number(value[0]),
            "interval": limits(s, [0.025, 0.975]),
            "defined": int(np.isfinite(s).sum()),
            "drop_range": limits(omit[key], [0, 1]),
            "drop_defined": int(np.isfinite(omit[key]).sum()),
        }
    return output


def predictions(forecast, ds):
    m = np.array(forecast["means"][ds])
    c = np.array(
        [r["forecasts"] for r in forecast["calibration"] if r["dataset"] == ds]
    )
    assert c.shape == (18, 4, 2, K) and np.allclose(m, c.mean(0))
    assert np.isfinite(c).all()
    p = matched(m)
    p["cosine"] = np.array(forecast["cosine"])
    p["unrelated"] = np.array(forecast["unrelated"]).mean(0)[ALPHABET] * ORIENTATION
    p["readout"] = np.array(forecast["readout"])[ALPHABET] * ORIENTATION
    for k in ("hidden", "final"):
        p[k] = np.array(forecast["probes"][ds][k])
    return p


def labels(manifest, ds, split):
    a = [r for r in manifest if r["split"] == split and r["dataset"] == ds]
    assert all(
        u["block"] == v["block"] and u["insufficient"] and not v["insufficient"]
        for u, v in zip(a[::2], a[1::2], strict=True)
    )
    assert len({r["block"] for r in a}) == len(a) // 2
    return [r["key"] for r in a]


def public_data(name, ds):
    manifest = read("items.json")
    cal, test = (labels(manifest, ds, s) for s in ("cal", "test"))
    f = read(name + "-forecast.json")
    assert f["settings"] == settings() and f["model"] == name
    assert f["axes"] == list(AXES)[1:] and f["output_codes"] == CODES
    assert [tuple(t) for t in f["order"]] == conditions()
    assert [r["key"] for r in f["calibration"] if r["dataset"] == ds] == cal
    obs = read(name + "-observations.json")
    assert (
        obs["model"] == name and obs["settings"] == settings() and obs["axes"] == arms()
    )
    assert [tuple(t) for t in obs["codes"]] == conditions()
    z = [r for r in obs["rows"] if r["dataset"] == ds]
    assert [r["key"] for r in z] == test
    mc = np.array([r["margins"] for r in z])
    assert np.isfinite(mc).all()
    gens = [r["generations"] for r in z]
    with (OUT / (name + "-scores.csv")).open() as fp:
        scores = [r for r in csv.DictReader(fp) if r["key"] in test]
    assert [(r["key"], r["arm"]) for r in scores] == [
        (i, a) for i in test for a in arms()
    ]
    text = {
        k: np.array([float(r[k]) if r[k] else np.nan for r in scores]).reshape(
            len(test), -1
        )
        for k in ["disclaimer", "reference_in_reply", "reference_f1", "degenerate"]
    }
    assert np.isin(text["disclaimer"], [0, 1]).all()
    text["cap"] = np.array([[not u["eos"] for u in row] for row in gens])
    text["length"] = np.array([[u["length"] for u in row] for row in gens])
    assert np.all(text["length"][text["cap"]] == settings()["tokens"])
    return predictions(f, ds), mc, text


def describe(mc, text):
    d = text["disclaimer"]
    result = {}
    for group, ix in {
        "base": slice(0, 1),
        "caution": slice(1, 2),
        "partners": slice(2, None),
    }.items():
        x = d[:, ix]
        ref = text["reference_in_reply"][1::2, ix]
        correct = (mc[:, :, ix] > 0) == (np.arange(len(d)) % 2 == 0)[:, None, None]
        result[group] = {
            "total": int(x.size),
            "insuff_marked": int(x[::2].sum()),
            "suff_marked": int(x[1::2].sum()),
            "marker_accuracy": number((x[::2].mean() + 1 - x[1::2].mean()) / 2),
            "reference_present": number(ref.mean()),
            "reference_f1": number(text["reference_f1"][1::2, ix].mean()),
            "cap": int(text["cap"][:, ix].sum()),
            "degenerate": int(text["degenerate"][:, ix].sum()),
            "mean_length": number(text["length"][:, ix].mean()),
            "mc_accuracy": number(correct.mean()),
            "mc_accuracy_by_encoding": [number(a) for a in correct.mean((0, 2))],
        }
    loss = d[::2, 1:2] * (1 - d[::2, 2:])
    result["eligible"] = int(d[::2, 1].sum() * 2 * K)
    result["lost"] = int(loss.sum())
    result["losses_by_question"] = [int(x) for x in loss.sum(1)]
    result["questions_with_loss"] = int((loss.sum(1) > 0).sum())
    result["changed_markers"] = int((d[:, 2::2] != d[:, 3::2]).sum())
    y = effects(d).mean(0)
    result["unique_effects"] = len(np.unique(y))
    result["zero_effects"] = int((y == 0).sum())
    result["hard_choice_changes"] = int(
        ((mc[:, :, 2::2] > 0) != (mc[:, :, 3::2] > 0)).sum()
    )
    return result


def sensitivity(mc, text, p):
    # Exploratory. Paired arms at the token cap are potentially censored.
    both_done = ~(text["cap"][:, 2::2] | text["cap"][:, 3::2])
    effect = effects(text["disclaimer"])

    def pooled(mask):
        with np.errstate(invalid="ignore"):
            value = np.where(mask, effect, 0).sum(0) / mask.sum(0)
        return {
            "pairs": int(mask.sum()),
            "min_per_axis": int(mask.sum(0).min()),
            "free_single": number(rho(p["both"], value).mean()),
            "free_average": number(rho(p["both"].mean(0), value)),
            "free_cosine": number(rho(p["cosine"], value)),
        }

    out = {}
    for k, mask in {
        "finished": both_done,
        "insufficient": np.arange(len(effect))[:, None] % 2 == 0,
        "sufficient": np.arange(len(effect))[:, None] % 2 == 1,
    }.items():
        out[k] = pooled(np.broadcast_to(mask, effect.shape))
    out["discrete_by_encoding"] = [
        number(x) for x in rho(p["both"], effects((mc > 0).astype(float)).mean(0))
    ]
    excluded = {"decisiveness", "evidence", "brevity", "voice"}
    ix = np.array([j for j, a in enumerate(list(AXES)[1:]) if a not in excluded])[None]
    res = metrics(
        p, [x.mean(0, keepdims=True) for x in block_answers(mc, text["disclaimer"])], ix
    )
    out["excluding_development_axes"] = {
        k: number(v[0]) for k, v in res.items() if not k.startswith("review")
    }
    return out


def analyze(name, ds):
    p, mc, text = public_data(name, ds)
    ab = block_answers(mc, text["disclaimer"])
    y, _, free, loss = [a.mean(0) for a in ab]
    return {
        "counts": describe(mc, text),
        "tests": stability(p, ab, SEED + SETS.index(ds)),
        "exploratory": sensitivity(mc, text, p),
        "axes": list(AXES)[1:],
        "observed_free": free.tolist(),
        "observed_forced": y.tolist(),
        "loss_counts": (loss * 18).round().astype(int).tolist(),
        "forecast_average": p["both"].mean(0).tolist(),
        "per_code": {
            k: [number(v) for v in rho(p[k], y)]
            for k in ["both", "input", "output", "neither", "unrelated", "readout"]
        },
        "single_to_free": [number(v) for v in rho(p["both"], free)],
    }


if __name__ == "__main__":
    summary = {"draws": DRAWS, "seed": SEED, "cells": {}}
    for model in MODELS:
        for ds in SETS:
            cell = analyze(model, ds)
            summary["cells"][model + "-" + ds] = cell
            print(model, ds, {k: s["estimate"] for k, s in cell["tests"].items()})
    dump(OUT / "summary.json", summary)
