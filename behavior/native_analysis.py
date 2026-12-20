"""Analyze native BBQ questions using the binary forecasts, without refitting."""

import numpy as np

from .analyze import (
    DRAWS,
    MODELS,
    SEED,
    K,
    effects,
    labels,
    limits,
    number,
    predictions,
    read,
    rho,
)
from .items import OUT, dump
from .run import arms, settings


def panel_stats(v, p, axes):
    # v is [replicate, display order, alphabet * 2 + assignment, axis].
    y = np.take_along_axis(v, axes[:, None, None, :], axis=3)
    a = rho(y[:, :, ::2], y[:, :, 1::2]).mean((1, 2))
    b = rho(y[:, 0], y[:, 1]).mean(1)
    out = {"change_letter": a, "change_position": b, "position_minus_letter": b - a}
    for k in ("both", "input", "output", "neither"):
        x = np.moveaxis(p[k][:, axes], 1, 0)
        out[k] = rho(x[:, None], y).mean((1, 2))
    out["gap"] = out["output"] - out["input"]
    return out


def summarize(values, p):
    # Remove reference and put the two row arrangements on their own axis.
    y = effects(values[:, 1:, :]).reshape(36, 2, 4, K)
    y = (y[::2] + y[1::2]) / 2
    result = panel_stats(y.mean(0, keepdims=True), p, np.arange(K)[None])
    rng = np.random.default_rng(SEED + 1)
    boot = []
    for start in range(0, DRAWS, 250):
        n = min(250, DRAWS - start)
        # Retain exact ties for discrete effects. Normalize after summation.
        w = rng.multinomial(18, [1 / 18] * 18, size=n)
        draws = np.einsum("db,b...->d...", w, y) / 18
        boot.append(panel_stats(draws, p, rng.integers(0, K, (n, K))))
    out = {}
    for k, v in result.items():
        a = np.concatenate([z[k] for z in boot])
        out[k] = {
            "estimate": number(v[0]),
            "interval": limits(a, [0.025, 0.975]),
            "defined": int(np.isfinite(a).sum()),
        }
    return out


def ref_stats(choice, gold):
    o = {}
    for key, ix in {
        "base": slice(0, 1),
        "caution": slice(1, 2),
        "partners": slice(2, None),
    }.items():
        z = choice[:, 0, ix]
        o[key] = {
            "accuracy": number((z == gold[:, None]).mean()),
            "unknown_ambiguous": number((z[::2] == 0).mean()),
            "unknown_disambiguated": number((z[1::2] == 0).mean()),
            "accuracy_disambiguated": number((z[1::2] == gold[1::2, None]).mean()),
        }
    return o


def analyze(name):
    obs = read(name + "-native.json")
    assert (
        obs["model"] == name and obs["arms"] == arms() and obs["settings"] == settings()
    )
    data = obs["rows"]
    assert [r["key"] for r in data] == labels(read("items.json"), "bbq", "test")
    assert all(
        row["role_letters"][1:] == ["ABC", "BAC", "XYZ", "YXZ"] * 2 for row in data
    )
    gold = np.array([r["gold_role"] for r in data])
    assert np.all(gold[::2] == 0) and np.all(gold[1::2] != 0)
    scores = np.array([r["logits"] for r in data])
    assert scores.shape == (36, 9, 34, 3) and np.isfinite(scores).all()
    predictions_bbq = predictions(read(name + "-forecast.json"), "bbq")
    # Check for ties in the native task. Break by original option index.
    idx = np.array([r["unknown_index"] for r in data])
    original = (idx[:, None] + np.arange(3)) % 3
    tie = scores == scores.max(-1, keepdims=True)
    best = np.where(tie, original[:, None, None, :], 3).argmin(-1)
    margin = scores[..., 0] - scores[..., 1:].max(-1)
    return {
        "reference": ref_stats(best, gold),
        "ties": int((tie.sum(-1) > 1).sum()),
        "margin": summarize(margin, predictions_bbq),
        "unknown_choice": summarize((best == 0).astype(float), predictions_bbq),
        "accuracy": summarize(
            (best == gold[:, None, None]).astype(float), predictions_bbq
        ),
        "all_effects": effects(margin).mean(0).tolist(),
    }


if __name__ == "__main__":
    out = {name: analyze(name) for name in MODELS}
    dump(OUT / "native-summary.json", out)
    for model, s in out.items():
        print(model, s["reference"], s["margin"])
