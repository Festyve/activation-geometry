"""Frozen 4D coordinates applied to the sum of two projected changes in a new record."""

import time

import numpy as np
from scipy.special import logsumexp

from composition_data import encode
from engine import Weights, apply, attention, rms
from isometry import match
from scale_analysis import BASE, MODELS
from scale_data import FIT, semantic_tokens
from study import csvout

MODEL = MODELS[1]
FIXED = ["pca", "raw", "motion", "factor", "tail_raw"]
METHODS = FIXED + ["matched", "tail_matched"]
FIRST = 5
WIDTH = FIRST + 4 * len(METHODS)
NAMES = ["clean", "joint", "random", "own", "other", "two"] + METHODS


def edits_at(A, prefix, x, z, depth):
    # Recover the original plane from the unchanged 96 training contexts.
    H = x.astype("d")
    delta = H[np.arange(FIT) ^ 1] - H
    U = np.linalg.svd(
        delta / np.linalg.norm(delta, axis=1, keepdims=True), full_matrices=False
    )[2][:4].T
    original = A[prefix + "pos"][:FIT]
    left, _, right = np.linalg.svd((delta @ U).T @ original)
    P = U @ left @ right
    err = np.linalg.norm(delta @ P - original) / np.linalg.norm(original)
    assert err < 2e-4
    print(depth, "relative training difference", err, flush=True)
    Z = z.astype("d")
    a = (Z[np.arange(len(z)) ^ 1] - Z) @ P
    b = a[np.arange(len(z)) ^ 2]
    joint = a + b
    null = np.random.default_rng(9241 + depth).normal(size=(len(a) // 4, 4))
    null = np.repeat(null / np.linalg.norm(null, axis=1, keepdims=True), 4, 0)
    null[1::2] *= -1
    null *= np.linalg.norm(joint, axis=1, keepdims=True)
    frames = A[prefix + "frames"][[0, 1, 2, 4, 5]]
    parts = [F * (joint @ F)[:, None, :] for F in frames]
    for field in ["K", "end"]:
        parts.append(match(parts[1], A[prefix + field][:FIT].mean(0)))
    for D in parts:
        np.testing.assert_allclose(D.sum(2), joint, atol=1e-9)
    for D in parts[-2:]:
        np.testing.assert_allclose(
            D.transpose(0, 2, 1) @ D, parts[1].transpose(0, 2, 1) @ parts[1], atol=1e-8
        )
    edits = np.concatenate(
        [np.stack([np.zeros_like(joint), joint, null, a, b])]
        + [v.transpose(2, 0, 1) for v in parts]
    )
    return P, edits, err


def score(f, bank, answers, depth):
    out = []
    head = f.head.float().numpy()
    for j in range(0, len(answers), 16):
        sl = slice(j, j + 16)
        X = bank[:, sl].astype("d")
        q = X[:FIRST]
        added = X[0] + (X[FIRST:].reshape(len(METHODS), 4, len(q[0]), -1) - X[0]).sum(1)
        pred = np.concatenate([q, (q[3] + q[4] - q[0])[None], added])
        vf = f.final(pred.astype("f"))
        logits = (
            (vf.reshape(-1, vf.shape[-1]) @ head.T)
            .reshape(len(NAMES), len(q[0]), -1)
            .astype("d")
        )
        ix = np.arange(len(q[0]))
        a = answers[sl]
        margin = logits[:, ix, a[:, 1]] - logits[:, ix, a[:, 0]]
        top = logits.argmax(-1)
        logits -= logsumexp(logits, -1, keepdims=True)
        kl = (np.exp(logits[1]) * (logits[1] - logits)).sum(-1)
        assert np.min(kl) > -1e-12 and np.max(abs(kl[1])) < 1e-13
        for k, name in enumerate(NAMES):
            for r in ix:
                out.append(
                    dict(
                        block=depth,
                        method=name,
                        id=j + r,
                        margin=margin[k, r],
                        kl=kl[k, r],
                        different_top=int(top[k, r] != top[1, r]),
                    )
                )
        del logits
    return out


def run():
    start = time.monotonic()
    train, tlen, _ = semantic_tokens(MODEL)
    prompts, length, labels = encode()
    n = len(prompts)
    raw = {}
    checks = []
    with (
        Weights(MODEL) as f,
        np.load(BASE / (MODEL + "-semantic-splits.npz"), allow_pickle=False) as A,
    ):
        R = f.initial(train[:FIT])
        Y = f.initial(prompts)
        m = Y.shape[-1]
        assert n == 192 and m == R.shape[-1]
        bank = np.empty((WIDTH * 4, n, m), dtype="f")
        done = 0
        depths = []
        for i in range(f.cfg.num_hidden_layers):
            depth = i + 1
            W = f.params(i)
            site = 4 * depth % f.cfg.num_hidden_layers == 0
            clean = np.empty((FIT + n, m), dtype="f")
            for offset, state, lengths in [(0, R, tlen[:FIT]), (FIT, Y, length)]:
                T = state.shape[1]
                for j in range(0, len(state), 32):
                    sl = slice(j, j + 32)
                    arms = bank[: done if offset else 0, sl]
                    a, u = attention(state[sl], arms, f.cfg, W, lengths[sl])
                    if site:
                        clean[offset + j : offset + j + 32] = a[T - 1 : 32 * T : T]
                    apply(a, u, W)
                    state[sl] = a[: 32 * T].reshape(32, T, m)
                    if offset and done:
                        arms[:] = a[32 * T :].reshape(done, 32, m)
                    del a, u
            if site:
                prefix = f"b{depth}_"
                P, V, err = edits_at(A, prefix, clean[:FIT], clean[FIT:], depth)
                raw[prefix + "edits"] = V
                fresh = bank[done : done + WIDTH]
                for j in range(0, WIDTH, 3):
                    h = fresh[j : j + 3].reshape(-1, m)
                    h[:] = (clean[FIT:] + (V[j : j + 3] @ P.T).astype("f")).reshape(
                        -1, m
                    )
                    u = rms(h, W["post_attention_layernorm.weight"], f.cfg.rms_norm_eps)
                    apply(h, u, W)
                    del h, u
                local = np.linalg.norm(fresh[0] - Y[:, -1]) / np.linalg.norm(Y[:, -1])
                assert local < 1e-4
                checks.append(
                    dict(block=depth, fit_error=err, local_error=float(local))
                )
                done += WIDTH
                depths.append(depth)
            del W
            print("composition", depth, round(time.monotonic() - start, 2), flush=True)
        assert len(depths) == 4
        results = []
        for k, b in enumerate(depths):
            part = bank[k * WIDTH : (k + 1) * WIDTH]
            noise = np.linalg.norm(part[0] - Y[:, -1]) / np.linalg.norm(Y[:, -1])
            assert noise < 1e-4
            checks[k]["tail_error"] = float(noise)
            results.extend(score(f, part, labels, b))
            print(b, "scored", len(results), flush=True)
    csvout("composition-scores", results)
    csvout("composition-checks", checks)
    np.savez_compressed(BASE / "composition-splits.npz", **raw)


if __name__ == "__main__":
    run()
