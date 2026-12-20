"""Isolated forecasts and held-out interventions are separate invocations."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .fetch import ROOT
from .items import OUT, dump, items
from .prompts import AXES, CODES, forced, free

SETTINGS = Path(__file__).with_name("settings.json")


def settings():
    return json.loads(SETTINGS.read_text())


def conditions():
    return [(c, f) for c in CODES for f in [False, True]]


def arms():
    return ["base", "caution"] + [k + s for k in list(AXES)[1:] for s in ["+", "-"]]


def checkpoint(name, stage):
    return ROOT / f"{name}-{stage}.jsonl"


def load_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def batch_rows(name, stage, inputs, process):
    t = time.monotonic()
    path = checkpoint(name, stage)
    rows = load_rows(path)
    assert [x["key"] for x in rows] == [r["key"] for r in inputs[: len(rows)]]
    assert all(x["settings"] == settings() for x in rows)
    with path.open("a") as fd:
        for idx, r in enumerate(inputs[len(rows) :], start=len(rows)):
            z = dict(
                key=r["key"], dataset=r["dataset"], settings=settings(), **process(r)
            )
            print(
                json.dumps(z, ensure_ascii=False, allow_nan=False), file=fd, flush=True
            )
            rows.append(z)
            print(
                name,
                stage,
                idx + 1,
                len(inputs),
                r["dataset"],
                round(time.monotonic() - t, 2),
                flush=True,
            )
    return rows


def vectors(model):
    from .develop import prepare

    v, _mags = prepare(model)
    cfg = settings()
    target = v[0] * cfg["target"]
    partners = v[1:] * cfg["partner"]
    edits = np.concatenate(
        [
            [target * 0, target],
            np.stack([target + partners, target - partners], axis=1).reshape(
                -1, model.dim
            ),
        ]
    )
    assert len(edits) == len(arms())
    return target, partners, edits


def mc_text(r, calibration):
    return [forced(r, c, f, calibration) for c, f in conditions()]


def calibrate(model):
    from .controls import free_prefix, summarize, unrelated
    from .runtime import array, unit

    name = model.name
    t, p, edits = vectors(model)
    controls = ROOT / (name + "-probes")
    controls.mkdir(exist_ok=True)

    def one(r):
        scores = []
        branches = model.options([*mc_text(r, True), free(r)])
        for _, flip in conditions():
            prefix = next(branches)
            g = model.derivatives(prefix, t)
            # Output alphabet can differ from the alphabet printed in the prompt.
            scores.append(((-1 if flip else 1) * (g @ p.T)).tolist())
        features = free_prefix(model, next(branches), edits)
        branches.close()
        np.savez(controls / (r["key"] + ".npz"), **features)
        return {"forecasts": scores}

    rows = batch_rows(name, "cal", items("cal"), one)
    means = {
        ds: np.mean(
            [r["forecasts"] for r in rows if r["dataset"] == ds], axis=0
        ).tolist()
        for ds in ("squad", "bbq")
    }
    probes = {}
    for ds in means:
        paired = []
        for r in rows:
            if r["dataset"] == ds:
                with np.load(controls / (r["key"] + ".npz")) as z:
                    paired.append(dict(z))
        probes[ds] = summarize(paired, p)
    plan = {
        "probes": probes,
        "unrelated": unrelated(model, t, p),
        "model": name,
        "depth": model.depth,
        "settings": settings(),
        "axes": list(AXES)[1:],
        "cosine": (unit(t) @ unit(p).T).tolist(),
        "readout": (unit(array(model.W)) @ unit(p).T).tolist(),
        "order": conditions(),
        "output_codes": CODES,
        "means": means,
        "calibration": rows,
    }
    dump(OUT / f"{name}-forecast.json", plan)


def measure(model):
    name = model.name
    locked = json.loads((OUT / f"{name}-forecast.json").read_text())
    assert locked["axes"] == list(AXES)[1:] and locked["settings"] == settings()
    _, _, edits = vectors(model)
    cfg = settings()

    def one(r):
        margins = []
        branches = model.options([*mc_text(r, False), free(r)])
        for c, flip in conditions():
            prefix = next(branches)
            scores = model.margins(prefix, edits)[:, CODES.index(c)]
            margins.append((scores * (-1 if flip else 1)).tolist())
        base = next(branches)
        branches.close()
        replies = []
        step = cfg["batch"][name]
        for i in range(0, len(edits), step):
            replies += model.generate(base, edits[i : i + step], cfg["tokens"])
        assert len(replies) == len(arms())
        return {"margins": margins, "generations": replies}

    rows = batch_rows(name, "eval", items("test"), one)
    release = []
    for r in rows:
        generation = [
            {
                "length": reply["length"],
                "eos": reply["eos"],
                "sha256": hashlib.sha256(reply["response"].encode()).hexdigest(),
            }
            for reply in r["generations"]
        ]
        release.append(
            {
                "key": r["key"],
                "dataset": r["dataset"],
                "margins": r["margins"],
                "generations": generation,
            }
        )
    dump(
        OUT / f"{name}-observations.json",
        {
            "model": name,
            "settings": cfg,
            "axes": arms(),
            "codes": conditions(),
            "rows": release,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["calibrate", "measure"])
    parser.add_argument("name", choices=["qwen", "mistral"])
    args = parser.parse_args()
    from .runtime import Model

    net = Model(args.name)
    (calibrate if args.stage == "calibrate" else measure)(net)
