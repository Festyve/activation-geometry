"""Float32, last-position counterfactuals for the tested Qwen2, Mistral and Llama checkpoints."""

import json
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from scipy.special import expit

from corpus import ROOT


class Weights(ExitStack):
    def __init__(self, name):
        super().__init__()
        torch.set_num_threads(4)
        root = ROOT / name
        self.cfg = c = SimpleNamespace(**json.loads((root / "config.json").read_text()))
        assert c.model_type in ("qwen2", "llama", "mistral") and c.hidden_act == "silu"
        assert not getattr(c, "use_sliding_window", False) and not getattr(
            c, "rope_scaling", None
        )
        assert c.model_type != "mistral" or c.sliding_window is None
        self.fs = {}
        for path in sorted(root.glob("model*.safetensors")):
            f = self.enter_context(safe_open(path, framework="pt", device="cpu"))
            self.fs.update({k: f for k in f.keys()})
        self.emb = self.tensor("model.embed_tokens.weight")
        self.head = self.emb if c.tie_word_embeddings else self.tensor("lm_head.weight")

    def tensor(self, k):
        return self.fs[k].get_tensor(k)

    def params(self, i):
        base = f"model.layers.{i}."
        return {
            k[len(base) :]: self.tensor(k).float().numpy()
            for k in self.fs
            if k.startswith(base)
        }

    def initial(self, ids):
        return self.emb[torch.from_numpy(ids)].float().numpy()

    def final(self, r):
        return rms(
            r, self.tensor("model.norm.weight").float().numpy(), self.cfg.rms_norm_eps
        )


def rms(x, w, eps):
    return x * (1 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def rope(x, theta, offset=0):
    # x has shape [sequence or arm, position, head, channel].
    d = x.shape[-1] // 2
    phase = np.arange(offset, offset + x.shape[1], dtype="f")[
        :, None, None
    ] * theta ** (-np.arange(d, dtype="f") / d)
    c, s = np.cos(phase), np.sin(phase)
    l, r = x[..., :d], x[..., d:]
    return np.concatenate([l * c - r * s, l * s + r * c], axis=-1)


def softmax(a):
    a -= a.max(-1, keepdims=True)
    np.exp(a, out=a)
    a /= a.sum(-1, keepdims=True)
    return a


def attention(r, arms, c, w, lengths=None):
    """r[n,t,width], arms[a,b,width] where b is a suffix of n. Only their last tokens change."""
    n, t, m = r.shape
    a, b, _ = arms.shape
    h, k = c.num_attention_heads, c.num_key_value_heads
    d = m // h
    assert d * h == m and h % k == 0
    z = np.concatenate([r.reshape(-1, m), arms.reshape(-1, m)])
    x = rms(z, w["input_layernorm.weight"], c.rms_norm_eps)

    def project(op, num, rotate):
        key = "self_attn." + op + "_proj."
        u = x @ w[key + "weight"].T
        if key + "bias" in w:
            u += w[key + "bias"]
        v = u[: n * t].reshape(n, t, num, d)
        v2 = u[n * t :].reshape(a * b, 1, num, d)
        if rotate:
            v = rope(v, c.rope_theta)
            v2 = rope(v2, c.rope_theta, t - 1)
        return v.transpose(0, 2, 1, 3), v2.reshape(a, b, num, d).transpose(1, 2, 0, 3)

    Q, q = project("q", h, True)
    K, ll = project("k", k, True)
    V, v = project("v", k, False)
    out = np.empty_like(z)
    scale = np.float32(1 / np.sqrt(d))
    mask = np.triu(np.full((t, t), -np.inf, dtype="f"), 1)
    if lengths is not None:
        assert len(lengths) == n and min(lengths) > 0 and max(lengths) <= t
        valid = np.arange(t)[None, :] >= t - np.asarray(lengths)[:, None]
        # Ignore left padding at real queries. Dummy queries keep a finite self logit.
        mask = np.where(
            valid[:, None, :, None] & ~valid[:, None, None, :], -np.inf, mask
        ).astype("f")
    # Combine query heads with positions inside each KV group.
    p = softmax(
        (Q.reshape(n, k, -1, d) @ K.swapaxes(-2, -1) * scale).reshape(n, h, t, t) + mask
    )
    base = p.reshape(n, k, -1, t) @ V
    out[: n * t] = base.reshape(n, h, t, d).transpose(0, 2, 1, 3).reshape(-1, m)
    if a:
        logits = (q.reshape(b, k, -1, d) @ K[-b:].swapaxes(-2, -1)).reshape(b, h, a, t)
        logits[..., -1] = (
            (q.reshape(b, k, h // k, a, d) * ll[:, :, None]).sum(-1).reshape(b, h, a)
        )
        if lengths is not None:
            logits += mask[-b:, :, -1:, :]
        p = softmax(logits * scale)
        last = p[..., -1:].reshape(b, k, h // k, a, 1).copy()
        p[..., -1] = 0
        v2 = (p.reshape(b, k, -1, t) @ V[-b:]).reshape(b, k, h // k, a, d) + last * v[
            :, :, None
        ]
        out[n * t :] = v2.reshape(b, h, a, d).transpose(2, 0, 1, 3).reshape(-1, m)
    z += out @ w["self_attn.o_proj.weight"].T
    return z, rms(z, w["post_attention_layernorm.weight"], c.rms_norm_eps)


def mlp(x, w):
    g = x @ w["mlp.gate_proj.weight"].T
    g *= expit(g)
    g *= x @ w["mlp.up_proj.weight"].T
    return g @ w["mlp.down_proj.weight"].T


def apply(z, x, w):
    for i in range(0, len(z), 768):
        z[i : i + 768] += mlp(x[i : i + 768], w)


def jets(x, P, w):
    """Exact derivatives of the block update at x along the columns of P."""
    a, b, o = [w["mlp." + k + "_proj.weight"].T for k in ("gate", "up", "down")]
    A, C = P.T @ a, P.T @ b
    d = len(A)
    i, j = np.triu_indices(d)
    AC = A[i] * C[j] + A[j] * C[i]
    AA = A[i] * A[j]
    n, m = x.shape
    jac = np.empty((n, d, m), dtype="f")
    hess = np.empty((n, d, d, m), dtype="f")
    for k in range(0, n, 12):
        ix = slice(k, k + 12)
        g, u = x[ix] @ a, x[ix] @ b
        p = expit(g)
        f = g * p
        df = p + g * p * (1 - p)
        ddf = p * (1 - p) * (2 + g * (1 - 2 * p))
        first = (df * u)[:, None] * A + f[:, None] * C
        second = (ddf * u)[:, None] * AA + df[:, None] * AC
        jac[ix] = (first.reshape(-1, len(o)) @ o).reshape(-1, d, m)
        h = (second.reshape(-1, len(o)) @ o).reshape(-1, len(i), m)
        hess[ix, i, j] = h
        hess[ix, j, i] = h
    return jac, hess
