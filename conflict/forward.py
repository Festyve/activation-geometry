"""Float32 forward and VJP at the final prompt position. No gradients of weights."""

import numpy as np
import torch
import torch.nn.functional as F

from engine import apply, attention, rope

from .library import pad


def start(f, prompts, depth):
    ids, lengths = pad(prompts)
    n, t = ids.shape
    r = f.initial(ids)
    for i in range(depth):
        w = f.params(i)
        z, x = attention(r, np.empty((0, n, r.shape[-1]), dtype="f"), f.cfg, w, lengths)
        apply(z, x, w)
        r = z.reshape(n, t, -1)
    return r, lengths


def contrasts(f, prompts, depth):
    r, _ = start(f, prompts, depth)
    h = r[:, -1].reshape(-1, 8, 2, r.shape[-1])
    return (h[:, :, 0] - h[:, :, 1]).mean(1)


def tail(f, depth, prefix, changes, labels=None, grad=False):
    """Run A candidate changes on each of N prompts. Return A x N x D or A x N margins."""
    r, lengths = prefix
    c = f.cfg
    n, t, m = r.shape
    h, k = c.num_attention_heads, c.num_key_value_heads
    d = m // h
    assert changes.shape[1:] == (n, m)
    a = len(changes)
    delta = torch.from_numpy(changes.astype("f", copy=False)).requires_grad_(grad)
    x = torch.from_numpy(r[:, -1]) + delta
    bias = torch.from_numpy(
        np.where(np.arange(t)[None, :] < t - lengths[:, None], -np.inf, 0).astype("f")
    )[:, None, None, None, :]
    # Rotation on the last token. For the immutable prefix use engine.rope.
    phase = (t - 1) * c.rope_theta ** (-np.arange(d // 2, dtype="f") / (d // 2))
    cs, sn = torch.from_numpy(np.cos(phase)), torch.from_numpy(np.sin(phase))

    def norm(q, key):
        return (
            q
            * torch.rsqrt((q * q).mean(-1, keepdim=True) + c.rms_norm_eps)
            * tw[key + ".weight"]
        )

    def proj(q, key):
        return F.linear(q, tw[key + ".weight"], tw.get(key + ".bias"))

    def rotate(q):
        l, b = q.chunk(2, dim=-1)
        return torch.cat((cs * l - sn * b, cs * b + sn * l), -1)

    for layer in range(depth, c.num_hidden_layers):
        w = f.params(layer)
        tw = {key: torch.from_numpy(v) for key, v in w.items()}
        # Context is independent of the intervened final position by causality.
        base = norm(torch.from_numpy(r[:, :-1]), "input_layernorm")
        p = proj(base, "self_attn.k_proj").view(n, t - 1, k, d)
        K = torch.from_numpy(rope(p.numpy(), c.rope_theta)).transpose(1, 2)
        V = proj(base, "self_attn.v_proj").view(n, t - 1, k, d).transpose(1, 2)
        u = norm(x, "input_layernorm")
        q = rotate(proj(u, "self_attn.q_proj").view(a, n, k, h // k, d)).permute(
            1, 2, 3, 0, 4
        )
        lastk = (
            rotate(proj(u, "self_attn.k_proj").view(a, n, k, d))
            .permute(1, 2, 0, 3)
            .unsqueeze(2)
        )
        lastv = (
            proj(u, "self_attn.v_proj")
            .view(a, n, k, d)
            .permute(1, 2, 0, 3)
            .unsqueeze(2)
        )
        log = (q.reshape(n, k, -1, d) @ K.transpose(-2, -1)).reshape(
            n, k, h // k, a, t - 1
        )
        weights = torch.softmax(
            torch.cat((log, (q * lastk).sum(-1, keepdim=True)), -1) * (d**-0.5) + bias,
            -1,
        )
        att = (weights[..., :-1].reshape(n, k, -1, t - 1) @ V).reshape(
            n, k, h // k, a, d
        ) + weights[..., -1:] * lastv
        x = x + proj(att.permute(3, 0, 1, 2, 4).reshape(a, n, m), "self_attn.o_proj")
        u = norm(x, "post_attention_layernorm")
        # Limit temporary memory in the forward-only path.
        chunks = []
        for rows in u.reshape(-1, m).split(2048):
            chunks.append(
                proj(
                    F.silu(proj(rows, "mlp.gate_proj")) * proj(rows, "mlp.up_proj"),
                    "mlp.down_proj",
                )
            )
        x = x + torch.cat(chunks).reshape(a, n, m)
        if layer + 1 < c.num_hidden_layers:
            z, y = attention(r, np.empty((0, n, m), dtype="f"), c, w, lengths)
            apply(z, y, w)
            r = z.reshape(n, t, m)
    tw = {"norm.weight": f.tensor("model.norm.weight").float()}
    out = norm(x, "norm")
    if labels is None:
        assert not grad
        return out.detach().numpy()
    rows = f.head[torch.from_numpy(labels)].float()
    scores = (out * (rows[:, 0] - rows[:, 1])).sum(-1)
    if grad:
        return scores.detach().numpy(), torch.autograd.grad(scores.sum(), delta)[
            0
        ].numpy()
    return scores.detach().numpy()


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
