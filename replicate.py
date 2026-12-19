"""A frozen-frame replication on unseen documents with disjoint reciprocal donor pairs."""

import csv
import hashlib
import json
import sys
import time

import numpy as np
from tokenizers import Tokenizer

from corpus import DATA, ROOT, WT, digest, tokens, wiki
from engine import Weights, apply, attention
from study import ALL, OUT, csvout, diagnostics, donors, performance, predictions


def sample():
    rng = np.random.default_rng(373298)
    text = wiki("train")
    ix = rng.choice(
        [i for i, w in enumerate(text) if len(w) >= 200], size=512, replace=False
    )
    prompts = []
    info = []
    for i in ix:
        w = text[i]
        j = rng.integers(96, len(w) - 1)
        x = " ".join(w[j - 96 : j])
        y = " " + w[j]
        info.append(
            dict(
                article=int(i),
                end=int(j),
                sha256=hashlib.sha256((x + y).encode()).hexdigest(),
            )
        )
        prompts.append((x, y))
    assert len(set(s["sha256"] for s in info)) == 512
    spec = dict(
        source=WT + "train-00000-of-00001.parquet",
        sha256=digest(DATA / "train.parquet"),
        samples=info,
    )
    target = OUT / "replication-samples.json"
    if target.exists():
        assert spec == json.loads(target.read_text())
    else:
        target.write_text(json.dumps(spec, indent=1))
    return prompts


def encode(name):
    tok = Tokenizer.from_file(str(ROOT / name / "tokenizer.json"))
    ids = []
    labels = []
    for x, y in sample():
        a = tok.encode(x, add_special_tokens=False).ids
        b = tok.encode(x + y, add_special_tokens=False).ids
        assert len(a) >= 64 and a == b[: len(a)]
        ids.append(a[-64:])
        labels.append(b[len(a)])
    return np.array(ids), np.array(labels)


def freeze(f, name, stop=None):
    ids, _ = tokens(name)
    r = f.initial(ids)
    records = []
    for s in ["-axes", "-followup-axes"]:
        with open(OUT / (name + s + ".csv")) as fd:
            records.extend(csv.DictReader(fd))
    saved = {}
    for depth in range(1, f.cfg.num_hidden_layers + 1):
        w = f.params(depth - 1)
        z, x = attention(r, np.empty((0, 96, r.shape[-1]), dtype="f"), f.cfg, w)
        if 4 * depth % f.cfg.num_hidden_layers == 0:
            fit = x[31::32][:96]
            ctr = fit.astype("d")
            ctr -= ctr.mean(0)
            V = np.linalg.svd(ctr, full_matrices=False)[2]
            P = V[:4].T.astype("f").astype("d")
            # Set signs by the archived training projections from the original run.
            a = (fit[donors()[:96]] - fit) @ P
            b = np.load(ROOT / f"{name}-block{depth}-d4.npz")["Z"][:96]
            signs = np.sign((a * b).sum(0))
            P *= signs
            discrepancy = np.linalg.norm(a * signs - b) / np.linalg.norm(b)
            assert discrepancy < 0.001, discrepancy
            frames = {
                e["method"]: np.fromstring(e["columns"], sep=" ").reshape(4, 4).T
                for e in records
                if e["d"] == "4" and int(e["block"]) == depth
            }
            assert len(frames) == 7
            saved[depth] = (P, frames, discrepancy)
            if depth == stop:
                break
        apply(z, x, w)
        r = z.reshape(r.shape)
        del w, z, x
    return saved


def batch(f, name, frozen, ids, labels, start):
    n, t = ids.shape
    r = f.initial(ids)
    m = r.shape[-1]
    arms = np.empty((0, n, m), dtype="f")
    sites = {}
    for depth in range(1, f.cfg.num_hidden_layers + 1):
        w = f.params(depth - 1)
        z, x = attention(r, arms, f.cfg, w)
        if depth in frozen:
            P, frames, check = frozen[depth]
            src = x[t - 1 : n * t : t]
            diff = src[np.arange(n) ^ 1] - src
            pos = diff @ P
            joint = pos @ P.T
            fraction = (joint**2).sum(1) / (diff**2).sum(1)
            edits = [np.zeros_like(joint), joint]
            for U in frames.values():
                parts = (pos @ U).T[:, :, None] * (P @ U).T[:, None, :]
                assert np.max(abs(parts.sum(0) - joint)) < 1e-6
                edits.extend(parts)
            e = np.broadcast_to(z[t - 1 : n * t : t], (len(edits), n, m)).copy()
            apply(
                e.reshape(-1, m), (src + np.array(edits, dtype="f")).reshape(-1, m), w
            )
            del edits
        apply(z, x, w)
        r = z[: n * t].reshape(n, t, m)
        arms = z[n * t :].reshape(-1, n, m)
        if depth in frozen:
            local = diagnostics(e, r[:, -1], frames)
            sites[depth] = (
                slice(len(arms), len(arms) + len(e)),
                frames,
                local,
                fraction,
                check,
            )
            arms = np.concatenate([arms, e])
            del e
        del w, z, x
    for block, (ix, frames, local, frac, check) in sites.items():
        tail = diagnostics(arms[ix], r[:, -1], frames)
        v = predictions(arms[ix].astype("d"), frames)
        kl, bad, nll = performance(f, v, labels)
        for i, method in enumerate(frames):
            for k in range(n):
                row = dict(
                    model=name,
                    block=block,
                    id=start + k,
                    donor=(start + k) ^ 1,
                    method=method,
                    axis_replay=check,
                    edit_share=frac[k],
                    kl=kl[i + 2, k],
                    mismatch=int(bad[i + 2, k]),
                    clean_kl=kl[0, k],
                    clean_mismatch=int(bad[0, k]),
                    nll=nll[k],
                )
                for tag, res in [("local", local), ("tail", tail)]:
                    for key, value in res.items():
                        row[tag + "_" + key] = value[i, k] if key == "err" else value[k]
                yield row


def run(name):
    start = time.monotonic()
    ids, labels = encode(name)
    rows = []
    with Weights(name) as f:
        frozen = freeze(f, name)
        for k in range(0, len(ids), 128):
            rows.extend(
                batch(f, name, frozen, ids[k : k + 128], labels[k : k + 128], k)
            )
            print(
                name, k + 128, len(rows), round(time.monotonic() - start, 1), flush=True
            )
    assert len(rows) == 7 * 512 * 4
    csvout(name + "-replication", rows)


if __name__ == "__main__":
    if "--sample" in sys.argv:
        for name in ALL:
            print(name, encode(name)[0].shape)
    else:
        for name in sys.argv[1:] or ALL:
            run(name)
