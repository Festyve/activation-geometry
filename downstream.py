"""Calibrate a finite-step metric on training contexts through all remaining blocks."""

import time

import numpy as np
from scipy.special import softmax

from engine import apply, attention, rms
from geometry import jacobi
from isometry import match
from scale_data import FIT, data
from study import donors
from weighted import fit


def subspace(x, skip):
    index = np.arange(len(x)) ^ 1
    if not skip:
        index[:FIT] = donors()[:FIT]
    diff = x[index].astype("d") - x
    if skip:
        train = diff[:FIT] / np.linalg.norm(diff[:FIT], axis=1, keepdims=True)
    else:
        train = x[:FIT].astype("d") - x[:FIT].astype("d").mean(0)
    P = np.linalg.svd(train, full_matrices=False)[2][:4].T
    return P, train, diff


def directions(d):
    i, j = np.triu_indices(d, 1)
    I = np.eye(d)
    return np.vstack([I, (I[i] + I[j]) / np.sqrt(2)])


def polarize(z, d=4):
    """From [batch, 10 directions, output] to [batch, 16 tensors, output]."""
    i, j = np.triu_indices(d, 1)
    A = np.empty((len(z), d, d, z.shape[-1]), dtype=z.dtype)
    r = np.arange(d)
    A[:, r, r] = z[:, :d]
    A[:, i, j] = A[:, j, i] = z[:, d:] - (z[:, i] + z[:, j]) / 2
    return A.reshape(len(z), d * d, z.shape[-1])


def final_jvp(x, H, w, eps):
    scale = (np.mean(x * x, axis=1) + eps) ** (-0.5)
    dx = (x[:, None, :] * H).mean(2) * scale[:, None] ** 2
    return (H - x[:, None, :] * dx[:, :, None]) * w * scale[:, None, None]


def endpoint_gram(f, base, arms, step):
    n, m = base.shape
    K = np.empty((n, 16, 16))
    weight = f.tensor("model.norm.weight").float().numpy().astype("d")
    for k in range(0, n, 12):
        sl = slice(k, k + 12)
        x = base[sl].astype("d")
        dd = (arms[:10, sl].astype("d") + arms[10:, sl] - 2 * x).transpose(
            1, 0, 2
        ) / step**2
        A = final_jvp(x, dd, weight, f.cfg.rms_norm_eps)
        # Compute ten unembedded directions. Apply polarization before taking their covariance.
        v = (
            np.concatenate([f.final(x)[:, None, :], A], axis=1)
            .astype("f")
            .reshape(-1, m)
        )
        logits = np.empty((len(v), len(f.head)), dtype="f")
        for j in range(0, len(f.head), 8192):
            logits[:, j : j + 8192] = v @ f.head[j : j + 8192].float().numpy().T
        logits = logits.reshape(-1, 11, len(f.head))
        for i, L in enumerate(logits):
            p = softmax(L[0].astype("d"))
            vals = polarize(L[None, 1:].astype("d"))[0]
            vals -= (vals @ p)[:, None]
            G = (vals * p) @ vals.T
            K[k + i] = (G + G.T) / (2 * np.trace(G))
    assert np.isfinite(K).all()
    return K


class Calibrate:
    def __init__(self, name, suite, f):
        ids, lens, _ = data(name, suite)
        self.suite = suite
        self.skip = suite == "semantic"
        self.lens = lens[:FIT] if self.skip else None
        self.r = f.initial(ids[:FIT])
        self.arms = np.empty((80, FIT, self.r.shape[-1]), dtype="f")
        self.index = {}

    def layer(self, c, w, depth):
        site = 4 * depth % c.num_hidden_layers == 0
        n, t, m = self.r.shape
        offset = len(self.index) * 20
        if site:
            pre = np.empty((n, m), dtype="f")
            src = np.empty_like(pre)
        for k in range(0, n, 32):
            sl = slice(k, k + 32)
            old = self.arms[:offset, sl]
            z, x = attention(
                self.r[sl], old, c, w, self.lens[sl] if self.skip else None
            )
            if site:
                pre[sl] = z[t - 1 : 32 * t : t]
                src[sl] = x[t - 1 : 32 * t : t]
            apply(z, x, w)
            self.r[sl] = z[: 32 * t].reshape(32, t, m)
            old[:] = z[32 * t :].reshape(-1, 32, m)
            del z, x
        if site:
            x = pre if self.skip else src
            P, _, diff = subspace(x, self.skip)
            step = 0.5 * np.sqrt(np.mean(((diff @ P) ** 2).sum(1)))
            H = directions(4)
            delta = (step * np.vstack([H, -H]) @ P.T).astype("f")
            arm = self.arms[offset : offset + 20]
            arm[:] = pre
            y = x + delta[:, None, :]
            if self.skip:
                arm[:] = y
                y = rms(y, w["post_attention_layernorm.weight"], c.rms_norm_eps)
            apply(arm.reshape(-1, m), y.reshape(-1, m), w)
            self.index[depth] = (offset, P, step)

    def collect(self, f):
        output = {}
        for depth, (offset, P, h) in self.index.items():
            K = endpoint_gram(f, self.r[:, -1], self.arms[offset : offset + 20], h)
            output[depth] = (P, h, K)
            print("metric", self.suite, depth, "step", h, flush=True)
        return output


def calibrate(name, f):
    tic = time.monotonic()
    panels = [Calibrate(name, s, f) for s in ["semantic", "natural"]]
    for i in range(f.cfg.num_hidden_layers):
        w = f.params(i)
        for a in panels:
            a.layer(f.cfg, w, i + 1)
        del w
        if (i + 1) * 4 % f.cfg.num_hidden_layers == 0:
            print(
                "training through",
                i + 1,
                "elapsed",
                round(time.monotonic() - tic, 2),
                flush=True,
            )
    output = {a.suite: a.collect(f) for a in panels}
    print("calibrated", name, round(time.monotonic() - tic, 1), flush=True)
    return output


def extend(frames, parts, cal, P, pos):
    old, step, K = cal
    # Bring metric into the recomputed coordinates including possible changes of sign.
    T = old.T @ P
    np.testing.assert_allclose(T.T @ T, np.eye(4), atol=2.0e-8)
    R = np.kron(T, T)
    K = R.T @ K @ R
    H = K.mean(0)
    z = pos[FIT:]
    downstream = jacobi(H, 4, restarts=12)
    starts = {"pca": frames["pca"], "raw": downstream, "motion": frames["motion"]}
    F = fit({"H": K}, pos[:FIT], starts)["factor"]
    for key, U in [("tail_raw", downstream), ("tail_factor", F)]:
        frames[key] = U
        parts[key] = U[None, :, :] * (z @ U)[:, None, :]
    parts["tail_matched"] = match(parts["raw"], H)
    parts["tail_own"] = match(parts["tail_raw"], H)
    return K, step
