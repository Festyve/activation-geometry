"""Post hoc audit of the largest directional KLs using full Hugging Face sequence passes."""

import csv

import numpy as np
import torch

from corpus import ROOT
from engine import Weights
from replicate import encode, freeze
from study import OUT, csvout


def audit():
    from transformers import AutoConfig, AutoModel

    name = "Qwen2.5-3B"
    block = 9
    methods = ["pca", "paired"]
    ids, _ = encode(name)
    with open(OUT / (name + "-replication.csv")) as fd:
        ref = {
            (r["method"], int(r["id"])): float(r["kl"])
            for r in csv.DictReader(fd)
            if int(r["block"]) == block
        }
    ix = np.array(
        sorted(
            set(
                j
                for m in methods
                for j in sorted(range(len(ids)), key=lambda i: -ref[m, i])[:2]
            )
        )
    )
    n = len(ix)
    with Weights(name) as f, torch.inference_mode():
        P, frames, err = freeze(f, name, stop=block)[block]
        print("PCA replay error", err, "selected rows", ix, flush=True)
        cfg = AutoConfig.from_pretrained(ROOT / name, local_files_only=True)
        with torch.device("meta"):
            net = AutoModel.from_config(cfg, attn_implementation="eager")
        net.requires_grad_(False).eval()
        net.rotary_emb = type(net.rotary_emb)(cfg)
        for j, layer in enumerate(net.layers):

            def load(mod, args, i=j):
                prefix = f"model.layers.{i}."
                mod.load_state_dict(
                    {k: f.tensor(prefix + k).float() for k in mod.state_dict()},
                    assign=True,
                )

            def release(mod, args, out):
                mod.to_empty(device="meta")

            layer.register_forward_pre_hook(load)
            layer.register_forward_hook(release)
        net.norm.load_state_dict(
            {"weight": f.tensor("model.norm.weight").float()}, assign=True
        )

        def intervene(mod, args):
            x = args[0].clone()
            source = x[:n, -1].double()
            dx = x[-n:, -1].double() - source
            axes = torch.from_numpy(P)
            joint = (dx @ axes) @ axes.T
            x[n : 2 * n, -1] += joint.float()
            for j, m in enumerate(methods):
                basis = axes @ torch.from_numpy(frames[m])
                parts = (dx @ basis).T[:, :, None] * basis.T[:, None, :]
                torch.testing.assert_close(parts.sum(0), joint, rtol=1e-7, atol=1e-7)
                x[(2 + 4 * j) * n : (6 + 4 * j) * n, -1] += parts.reshape(
                    -1, dx.shape[-1]
                ).float()
            return (x,)

        net.layers[block - 1].mlp.register_forward_pre_hook(intervene)
        live = {}

        def pre_norm(mod, args):
            live.update(final=args[0][:, -1].double().clone())

        handle = net.norm.register_forward_pre_hook(pre_norm)
        # Each edited example gets an entire, separately evaluated 64-token sequence.
        data = np.concatenate([ids[ix]] * 10 + [ids[ix ^ 1]])
        net(inputs_embeds=torch.from_numpy(f.initial(data)), use_cache=False)
        s = live["final"].reshape(11, n, -1)
        base = s[0]
        predicted = torch.stack(
            [s[1], s[2:6].sum(0) - 3 * base, s[6:10].sum(0) - 3 * base]
        )
        handle.remove()
        normalized = net.norm(predicted.float())
        logits = torch.cat(
            [
                normalized @ f.head[j : j + 8192].float().T
                for j in range(0, len(f.head), 8192)
            ],
            -1,
        )
        lp = torch.log_softmax(logits.double(), dim=-1)
        kl = (lp[0].exp() * (lp[0] - lp[1:])).sum(-1)
        output = []
        for j, m in enumerate(methods):
            for i, index in enumerate(ix):
                a, b = ref[m, index], float(kl[j, i])
                output.append(
                    dict(
                        model=name,
                        block=block,
                        id=int(index),
                        method=m,
                        streamed=a,
                        full=b,
                        rel_diff=abs(a - b) / a,
                    )
                )
        print(output, flush=True)
        csvout("outlier-replay", output)


if __name__ == "__main__":
    audit()
