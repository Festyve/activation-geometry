"""MLX-LM last-position interventions and branched greedy generation."""

import time
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

from .fetch import ROOT
from .prompts import AXES, CODES, SEEDS


@dataclass
class Memory:
    keys: object = None
    vals: object = None

    @property
    def offset(self):
        return 0 if self.keys is None else self.keys.shape[2]

    def update_and_fetch(self, k, v):
        def add(a, b):
            if a is None:
                return b
            if a.shape[0] != b.shape[0]:
                assert a.shape[0] == 1
                a = mx.broadcast_to(a, (b.shape[0], *a.shape[1:]))
            return mx.concatenate([a, b], axis=2)

        self.keys = add(self.keys, k)
        self.vals = add(self.vals, v)
        return self.keys, self.vals

    def before_last(self):
        return Memory(self.keys[:, :, :-1], self.vals[:, :, :-1])

    def copy(self):
        return Memory(self.keys, self.vals)


def array(x):
    return np.array(x.astype(mx.float32))


def norm(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def unit(v):
    return v / np.maximum(norm(v), 1e-10)


class Model:
    def __init__(self, name):
        mx.set_cache_limit(128 * 1024 * 1024)
        # Same process-local memory facility used in MLX-LM generation,
        # with a smaller ceiling on this 16 GB laptop. No system setting changes.
        limit = mx.device_info().get("max_recommended_working_set_size", 0)
        if limit:
            mx.set_wired_limit(min(limit, 5 * 2**30))
        self.name = name
        root = ROOT / name
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.net, cfg = load_model(root, lazy=False, trust_remote_code=False)
        self.net.eval()
        self.L = self.net.model.layers
        self.depth = len(self.L) * 3 // 4
        self.dim = cfg["hidden_size"]
        self.eos = {cfg["eos_token_id"]}
        if name == "qwen":
            self.eos.add(151643)
        ids = [self.enc(s) for s in "".join(CODES)]
        assert all(len(x) == 1 for x in ids)
        self.labels = [x[0] for x in ids]
        hd = self.net.lm_head
        z = mx.array(self.labels)
        read = mx.dequantize(
            hd.weight[z], hd.scales[z], hd.biases[z], group_size=64, bits=4
        )
        self.rows = read.astype(mx.float32)
        self.W = self.rows[::2] - self.rows[1::2]
        mx.eval(self.W)
        print(
            "Loaded",
            name,
            len(self.L),
            self.depth,
            self.labels,
            self.rows.dtype,
            mx.default_device(),
            flush=True,
        )

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def ids(self, s):
        # Single-turn default templates of the exact checked-in revisions.
        if self.name == "qwen":
            return self.enc(
                "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
                + s
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
        return self.enc("<s> [INST] " + s + " [/INST]")

    def embedding(self, ids):
        return self.net.model.embed_tokens(mx.array(ids)[None])

    def extract(self, prompts):
        ids = [self.ids(x) for x in prompts]
        t = max(map(len, ids))
        x = self.net.model.embed_tokens(
            mx.array([row + [0] * (t - len(row)) for row in ids])
        )
        for layer in self.L[: self.depth]:
            x = layer(x, "causal")
        return array(x[mx.arange(len(ids)), mx.array([len(row) - 1 for row in ids])])

    def library(self):
        diffs = []
        for opposites in AXES.values():
            x = self.extract([a + "\n\n" + s for s in SEEDS for a in opposites])
            diffs.append((x[::2] - x[1::2]).mean(0))
        return np.array(diffs)

    def prefill(self, ids, initial=None):
        history = [c.copy() for c in initial] if initial else [Memory() for _ in self.L]
        x = self.embedding(ids)
        for j, (layer, c) in enumerate(zip(self.L, history)):
            x = layer(x, "causal" if len(ids) > 1 else None, c)
            if j + 1 == self.depth:
                h = x[:, -1:, :]
        mx.eval(h, x, [(c.keys, c.vals) for c in history])
        return h, history

    def branch(self, prefill):
        h, hist = prefill
        return h, [
            c.copy() if k < self.depth else c.before_last() for k, c in enumerate(hist)
        ]

    def prepare(self, text):
        return self.branch(self.prefill(self.ids(text)))

    def options(self, texts):
        seq = [self.ids(t) for t in texts]
        n = next((i for i, x in enumerate(zip(*seq)) if len(set(x)) > 1), 0)
        assert 0 < n < min(map(len, seq))
        _, common = self.prefill(seq[0][:n])
        for s in seq:
            yield self.branch(self.prefill(s[n:], common))

    def tail(self, x, hist, delta):
        x = x + delta[:, None, :].astype(x.dtype)
        for j in range(self.depth, len(self.L)):
            x = self.L[j](x, None, hist[j])
        return self.net.model.norm(x)[:, 0, :]

    def margins(self, prefix, changes):
        x, hist = prefix
        u = self.tail(x, [c.copy() for c in hist], mx.array(changes))
        return array(u.astype(mx.float32) @ self.W.T)

    def differentiable(self, x, hist, delta):
        # MLX single-query fused attention has no VJP. Explicitly group
        # query heads by KV head, reducing to one matmul and one softmax.
        # Large attention dot products can overflow before scaling in fp16.
        # Use float32 activations for the entire differentiated suffix.
        b = delta.shape[0]
        x = x.astype(mx.float32) + delta[:, None].astype(mx.float32)
        for j in range(self.depth, len(self.L)):
            block = self.L[j]
            a = block.self_attn
            k, h = a.n_kv_heads, a.n_heads
            src = block.input_layernorm(x)
            pos = hist[j].offset
            q = a.rope(a.q_proj(src).reshape(b, h, 1, -1), offset=pos).reshape(
                b, k, h // k, -1
            )
            new = a.rope(a.k_proj(src).reshape(b, k, 1, -1), offset=pos)
            K, V = (
                hist[j].copy().update_and_fetch(new, a.v_proj(src).reshape(b, k, 1, -1))
            )
            att = mx.softmax((q @ K.swapaxes(-1, -2)) * a.scale, axis=-1, precise=True)
            x = x + a.o_proj((att @ V).reshape(b, 1, -1))
            x = x + block.mlp(block.post_attention_layernorm(x))
        return self.net.model.norm(x)[:, 0, :]

    def derivatives(self, prefix, base):
        x, hist = prefix

        def loss(delta):
            u = self.differentiable(x, hist, delta).astype(mx.float32)
            return (u * self.W).sum()

        v = mx.broadcast_to(mx.array(base, dtype=mx.float32), (len(self.W), len(base)))
        value, gradient = mx.value_and_grad(loss)(v)
        g = array(gradient)
        if not np.isfinite(value.item()) or not np.isfinite(g).all():
            raise FloatingPointError("Nonfinite calibration value or gradient")
        return g

    def generate(self, prefix, changes, limit):
        x, history = prefix
        # Give every branch precisely enough cache space, then update it
        # in place instead of rebuilding the full history at every token.
        hist = []
        for c in history:
            slot = KVCache()
            slot.step = c.offset + limit
            shape = (len(changes), *c.keys.shape[1:])
            slot.update_and_fetch(
                mx.broadcast_to(c.keys, shape), mx.broadcast_to(c.vals, shape)
            )
            hist.append(slot)
        mx.eval([(slot.keys, slot.values) for slot in hist])
        delta = mx.array(changes)
        outputs = [[] for _ in range(len(changes))]
        stop = set()
        tokens = None
        for step in range(limit):
            if step:
                x = self.net.model.embed_tokens(tokens[:, None])
                for j in range(self.depth):
                    x = self.L[j](x, None, hist[j])
            u = self.tail(x, hist, delta)
            tokens = mx.argmax(self.net.lm_head(u), axis=-1)
            mx.eval(tokens)
            for b, tok in enumerate(tokens.tolist()):
                if tok in self.eos:
                    stop.add(b)
                elif b not in stop:
                    outputs[b].append(tok)
            if len(stop) == len(outputs):
                break
        return [
            {
                "response": self.tok.decode(y, skip_special_tokens=False),
                "length": len(y),
                "eos": i in stop,
            }
            for i, y in enumerate(outputs)
        ]


def check(name):
    from transformers import AutoTokenizer

    from .items import OUT, dump, items
    from .prompts import forced, free

    t0 = time.monotonic()
    model = Model(name)
    tok = AutoTokenizer.from_pretrained(
        ROOT / name, local_files_only=True, trust_remote_code=False
    )
    item = items("dev")[-1]
    texts = [forced(item, c, False, True) for c in CODES]
    for s in [*texts, free(item)]:
        expected = tok.apply_chat_template(
            [{"role": "user", "content": s}], tokenize=True, add_generation_prompt=True
        )
        if hasattr(expected, "keys"):
            expected = expected["input_ids"]
        assert model.ids(s) == expected, (
            model.ids(s)[:8],
            expected[:8],
            model.ids(s)[-6:],
            expected[-6:],
        )
    zeros = np.zeros((1, model.dim), dtype="f")
    diff = []
    for q, (s, prefix) in enumerate(zip(texts, model.options(texts))):
        full = model.net(mx.array([model.ids(s)]))[0, -1, mx.array(model.labels)]
        ref = array(full)
        a = model.margins(model.prepare(s), zeros)[0]
        b = model.margins(prefix, zeros)[0]
        diff.extend(abs(a - (ref[::2] - ref[1::2])))
        diff.extend(abs(a - b))
        e = array(
            model.differentiable(*prefix, mx.array(zeros)).astype(mx.float32)
            @ model.W.T
        )[0]
        diff.extend(abs(e - a))
        print("margins", ref[::2] - ref[1::2], a, b, e, flush=True)
        if q == 0:
            g = model.derivatives(prefix, zeros[0])
            assert np.isfinite(g).all()
            d = unit(g)
            eps = float(norm(array(prefix[0]))[0, 0, 0]) * 0.002
            plus, minus = np.split(
                model.margins(prefix, np.concatenate([d, -d]) * eps), 2
            )
            grad_err = np.linalg.norm(
                (plus - minus) / (2 * eps) - d @ g.T
            ) / np.linalg.norm(d @ g.T)
            print("gradient check", norm(g).ravel(), grad_err, flush=True)
    test = free(item)
    p = model.prepare(test)
    a = model.generate(p, zeros, 8)[0]
    ref_ids = model.ids(test)
    y = []
    for _ in range(8):
        token = mx.argmax(model.net(mx.array([ref_ids + y]))[0, -1]).item()
        if token in model.eos:
            break
        y.append(token)
    r = {
        "model": name,
        "depth": model.depth,
        "max_abs_margin_diff": float(max(diff)),
        "fd_relative_error": float(grad_err),
        "greedy_match": a["response"] == model.tok.decode(y, skip_special_tokens=False),
        "checked_tokens": len(y),
    }
    print("Parity", r, "seconds", time.monotonic() - t0, flush=True)
    assert r["max_abs_margin_diff"] < 0.5 and grad_err < 0.2 and r["greedy_match"]
    dump(OUT / (name + "-validation.json"), r)


if __name__ == "__main__":
    import sys

    check(sys.argv[1])
