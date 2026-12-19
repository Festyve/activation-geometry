"""Compare real full forward passes and an edited prefix to Transformers (CPU)."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from corpus import ROOT, tokens
from engine import Weights, apply, attention, jets


def validate(name):
    from transformers import AutoConfig, AutoModel

    ids = tokens(name)[0][:4]
    with Weights(name) as f, torch.inference_mode():
        c = f.cfg
        n, t = ids.shape
        m = c.hidden_size
        cfg = AutoConfig.from_pretrained(ROOT / name, local_files_only=True)
        with torch.device("meta"):
            net = AutoModel.from_config(cfg, attn_implementation="eager")
        net.requires_grad_(False).eval()
        net.rotary_emb = type(net.rotary_emb)(cfg)

        # Load one transformer block at a time for parity even on 16GB hosts.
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
        rn = f.initial(ids)
        r = rn.copy()
        arms = np.empty((0, n, m), dtype="f")
        site = c.num_hidden_layers // 4 - 1
        delta = np.random.default_rng(245).normal(size=(n, m)).astype("f")

        def edit(mod, args):
            x = args[0].clone()
            x[n:, -1, :] += torch.from_numpy(delta)
            return (x,)

        net.layers[site].mlp.register_forward_pre_hook(edit)
        for i in range(c.num_hidden_layers):
            w = f.params(i)
            z, x = attention(r, arms, c, w)
            if i == site:
                delta *= 0.1 * x.std()
                ix = np.arange(t - 1, n * t, t)
                z = np.concatenate([z, z[ix]])
                x = np.concatenate([x, x[ix] + delta])
                check = check_jets(x[ix], w)
            apply(z, x, w)
            r = z[: n * t].reshape(n, t, m)
            arms = z[n * t :].reshape(-1, n, m)
            del w
        a = f.final(np.concatenate([r[:, -1], arms[0]]))
        b = (
            net(
                inputs_embeds=torch.from_numpy(np.concatenate([rn, rn])),
                use_cache=False,
            )
            .last_hidden_state[:, -1]
            .numpy()
        )
        diff = np.linalg.norm(b - a, axis=-1) / np.linalg.norm(b, axis=-1)
        top = []
        for state in [a, b]:
            logits = np.hstack(
                [
                    state @ f.head[k : k + 8192].float().numpy().T
                    for k in range(0, len(f.head), 8192)
                ]
            )
            top.append(logits.argmax(-1))
        result = dict(
            model=name,
            clean_rel_max=float(diff[:n].max()),
            edited_rel_max=float(diff[n:].max()),
            top_matches=int(sum(top[0] == top[1])),
            examples=2 * n,
            **check,
        )
        print(result, flush=True)
        assert diff.max() < 0.01
        Path("results", name + "-validation.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )


def check_jets(x, w):
    # Float64 automatic differentiation in two directions on one input.
    P = np.linalg.qr(np.random.default_rng(878).normal(size=(x.shape[1], 2)))[0].astype(
        "f"
    )
    J, H = jets(x[:1], P, w)
    with torch.inference_mode(False), torch.enable_grad():
        a, b, c = [
            torch.tensor(w["mlp." + k + "_proj.weight"], dtype=torch.float64)
            for k in ("gate", "up", "down")
        ]

        def fn(z):
            return c @ (torch.nn.functional.silu(a @ z) * (b @ z))

        base = torch.tensor(x[0], dtype=torch.float64)
        u, v = torch.tensor(P.T, dtype=torch.float64)

        def first(z):
            return torch.func.jvp(fn, (z,), (u,))[1]

        j, h = torch.func.jvp(first, (base,), (v,))

        def err(a, b):
            return float(np.linalg.norm(a - b.numpy()) / np.linalg.norm(b.numpy()))

        r = dict(jac_rel=err(J[0, 0], j), cross_rel=err(H[0, 0, 1], h))
        assert max(r.values()) < 0.0001
        return r


if __name__ == "__main__":
    for model in sys.argv[1:]:
        validate(model)
