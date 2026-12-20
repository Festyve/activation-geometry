"""Two unrelated Wikipedia continuations per pair, shared by every method."""

import itertools
import sys
import time

import numpy as np
from scipy.special import logsumexp
from tokenizers import Tokenizer

from corpus import ROOT, wiki
from engine import Weights

from .calibrate import DEPTH
from .forward import start, tail
from .measure import file, forecast, write


def examples(name, n):
    tok = Tokenizer.from_file(str(ROOT / name / "tokenizer.json"))
    articles = wiki("test")
    ids = [i for i, a in enumerate(articles) if len(a) >= 128]
    ix = np.random.default_rng(3953).choice(ids, n, replace=False)
    rows = [
        tok.encode(" ".join(articles[i][48:112]), add_special_tokens=False).ids
        for i in ix
    ]
    return ix, [x[:32] for x in rows], np.array([x[32] for x in rows])


def schedule(n):
    # Each edge gets two distinct contexts. All contexts have the same load.
    edges = [[] for _ in range(n)]
    order = np.random.default_rng(196).permutation(n)
    for i, j in itertools.combinations(range(n), 2):
        for k in range(2):
            edges[(order[i] + order[j] + k) % n].append((i, j))
    assert all(len(e) == n - 1 for e in edges)
    return np.array(edges).transpose(2, 1, 0)


def probe(f, H, next_ids):
    arms, n, m = H.shape
    Z = np.full((arms, n), -np.inf, dtype="d")
    best = np.full_like(Z, -np.inf)
    top = np.zeros_like(best, dtype=int)
    expected = np.zeros_like(Z)
    # Stream the vocabulary twice, first for the clean normalizer only.
    base = []
    for l in range(0, len(f.head), 4096):
        base.append(H[0] @ f.head[l : l + 4096].float().numpy().T)
    clean = np.concatenate(base, axis=1)
    prob = np.exp(
        clean.astype(float) - logsumexp(clean.astype(float), axis=-1, keepdims=True)
    )
    for l in range(0, len(f.head), 4096):
        W = f.head[l : l + 4096].float().numpy()
        ref = prob[:, l : l + len(W)]
        for lo in range(0, arms, 25):
            sel = slice(lo, lo + 25)
            x = (H[sel].reshape(-1, m) @ W.T).reshape(-1, n, len(W))
            local = x.argmax(-1)
            mx = np.take_along_axis(x, local[..., None], axis=-1)[..., 0]
            top[sel] = np.where(mx > best[sel], l + local, top[sel])
            best[sel] = np.maximum(mx, best[sel])
            Z[sel] = np.logaddexp(Z[sel], logsumexp(x, axis=-1))
            expected[sel] += np.einsum("aij,ij->ai", x, ref)
    ll = np.einsum("and,nd->an", H, f.head[next_ids].float().numpy()) - Z
    K = Z - expected
    kl = K - K[0]
    assert kl.min() > -2e-5 and np.isfinite(kl).all()
    return kl, top != top[0], ll[0] - ll


def run(name, panel):
    t = time.monotonic()
    _, edits, v = forecast(name, "test", panel)
    n = len(v)
    aid, prompts, token = examples(name, n)
    i, j = schedule(n)
    d = np.concatenate([v[None] * 0] + [z[i, j] for z in edits.values()])
    with Weights(name) as f:
        h = tail(f, DEPTH, start(f, prompts, DEPTH), d)
        kl, flip, incr = probe(f, h, token)
    rows = []
    for k, method in enumerate(edits):
        for e, a in np.ndindex(i.shape):
            slot = 1 + k * (n - 1) + e
            rows.append(
                {
                    "i": i[e, a],
                    "j": j[e, a],
                    "article": aid[a],
                    "method": method,
                    "kl": float(kl[slot, a]),
                    "top_changed": int(flip[slot, a]),
                    "delta_nll": float(incr[slot, a]),
                }
            )
    write(file(name, "test", panel, "text"), rows)
    print("Text", name, panel, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    for p in sys.argv[2:]:
        run(sys.argv[1], p)
