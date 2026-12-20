"""Check both intervention paths against full padded HF sequences including all layers."""

import json
import sys

import numpy as np
import torch
from transformers import AutoConfig, AutoModel

from corpus import ROOT
from engine import Weights, apply, attention, rms
from scale_data import FIT, MODELS, OUT, data
from test_isometry import jets_check


def cases(name):
    a, b = [], []
    for suite in ("semantic", "natural"):
        ids, lens, _ = data(name, suite)
        ix = (
            [FIT, FIT + 48, FIT + 97, FIT + 193]
            if suite == "semantic"
            else list(range(FIT, FIT + 4))
        )
        a.extend(ids[i, -lens[i] :] for i in ix)
        b.extend(lens[ix])
    pad = np.zeros((len(a), max(b)), dtype=np.int64)
    for i, row in enumerate(a):
        pad[i, -len(row) :] = row
    return pad, np.array(b)


def top(f, a):
    return np.hstack(
        [
            a @ f.head[k : k + 8192].float().numpy().T
            for k in range(0, len(f.head), 8192)
        ]
    ).argmax(1)


def validate(name, save):
    ids, lens = cases(name)
    with Weights(name) as f, torch.inference_mode():
        n, t = ids.shape
        cut = n // 2
        m = f.cfg.hidden_size
        cfg = AutoConfig.from_pretrained(ROOT / name, local_files_only=True)
        with torch.device("meta"):
            net = AutoModel.from_config(cfg, attn_implementation="eager")
        net.requires_grad_(False).eval()
        net.rotary_emb = type(net.rotary_emb)(cfg)

        def install(i):
            def load(mod, args):
                prefix = f"model.layers.{i}."
                mod.load_state_dict(
                    {k: f.tensor(prefix + k).float() for k in mod.state_dict()},
                    assign=True,
                )

            def empty(mod, args, out):
                mod.to_empty(device="meta")

            return load, empty

        for i, layer in enumerate(net.layers):
            pre, post = install(i)
            layer.register_forward_pre_hook(pre)
            layer.register_forward_hook(post)
        net.norm.load_state_dict(
            {"weight": f.tensor("model.norm.weight").float()}, assign=True
        )
        site = cfg.num_hidden_layers // 4 - 1
        rng = np.random.default_rng(7955)
        delta = rng.normal(size=(n, m)).astype("f")

        def path(mod, args, out):
            u = out[0].clone()
            u[n : n + cut, -1] += torch.from_numpy(delta[:cut])
            return (u, *out[1:])

        def fixed(mod, args):
            x = args[0].clone()
            x[n + cut :, -1] += torch.from_numpy(delta[cut:])
            return (x,)

        net.layers[site].self_attn.register_forward_hook(path)
        net.layers[site].mlp.register_forward_pre_hook(fixed)
        start = f.initial(ids)
        r = start.copy()
        arms = np.empty((0, n, m), dtype="f")
        for i in range(cfg.num_hidden_layers):
            w = f.params(i)
            z, x = attention(r, arms, f.cfg, w, lens)
            if i == site:
                p = z[t - 1 : n * t : t].copy()
                q = x[t - 1 : n * t : t].copy()
                delta[:cut] *= 0.2 * p[:cut].std(1, keepdims=True)
                delta[cut:] *= 0.2 * q[cut:].std(1, keepdims=True)
                p[:cut] += delta[:cut]
                q[:cut] = rms(
                    p[:cut], w["post_attention_layernorm.weight"], cfg.rms_norm_eps
                )
                q[cut:] += delta[cut:]
                z = np.vstack([z, p])
                x = np.vstack([x, q])
            apply(z, x, w)
            r = z[: n * t].reshape(n, t, m)
            arms = z[n * t :].reshape(-1, n, m)
            del w
        ours = f.final(np.concatenate([r[:, -1], arms[0]]))
        mask = np.arange(t) >= t - lens[:, None]
        alt = (
            net(
                inputs_embeds=torch.from_numpy(np.concatenate([start, start])),
                attention_mask=torch.from_numpy(
                    np.vstack([mask, mask]).astype(np.int64)
                ),
                use_cache=False,
            )
            .last_hidden_state[:, -1]
            .numpy()
        )
        rel = np.linalg.norm(alt - ours, axis=1) / np.linalg.norm(alt, axis=1)
        counts = int((top(f, alt) == top(f, ours)).sum())
        record = dict(
            model=name,
            examples=2 * n,
            top_agree=counts,
            clean_relative_max=float(rel[:n].max()),
            semantic_relative_max=float(rel[n : n + cut].max()),
            natural_relative_max=float(rel[n + cut :].max()),
        )
        print(record, flush=True)
        assert rel.max() < 0.001 and counts >= 2 * n - 1
        if save:
            (OUT / (name + "-scale-validation.json")).write_text(
                json.dumps(record, indent=2) + "\n"
            )


if __name__ == "__main__":
    jets_check()
    for name in sys.argv[1:] or MODELS:
        validate(name, name in MODELS)
