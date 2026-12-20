"""Secondary controls motivated by the Qwen results. Original forecasts stay fixed."""

import sys

import numpy as np
from scipy.stats import spearmanr

from .report import MODELS, OUT, N, capture, collate, design, interval, read, save


def extra(name):
    from engine import Weights

    from .calibrate import DEPTH, cache
    from .compose import combine
    from .forward import start, tail, unit
    from .library import build
    from .measure import write

    prefix = f"{name}-test-transfer"
    with np.load(cache(name, "test", "transfer")) as table:
        V = table["V"]
        sc = table["scores"][1].astype(float)
        g = table["G"].astype(float)
        w = table["W"].astype(float)
        _, edits = combine(table)
    n = len(V)
    length = np.linalg.norm(V, axis=1, keepdims=True)
    p = 1 / (1 + np.exp(-sc / 0.75))
    direction = unit(np.einsum("it,itd->id", p * (1 - p), g[1]))
    alone = {
        "sum": V,
        "independent": unit(V + 0.1 * length * direction) * length,
        "gradient": unit(g[1].mean(1)) * length,
        "clean_gradient": unit(g[0].mean(1)) * length,
        "blend": unit(unit(g[0].mean(1)) + unit(V)) * length,
        "readout": unit(w.mean(1)) * length,
    }
    S = V[:, None] + V[None, :]
    for k, A in alone.items():
        z = unit(A[:, None] + A[None, :]) * np.linalg.norm(S, axis=2, keepdims=True)
        assert np.allclose(z, edits[k], atol=3e-5)
    with Weights(name) as f:
        _, ps, lab = build(name, "test", "transfer", "evaluate")
        arms = np.repeat(np.stack(list(alone.values())), 8, axis=1)
        y = tail(f, DEPTH, start(f, ps, DEPTH), arms, lab).reshape(len(alone), n, 8)
        rows = [
            dict(
                i=i,
                prompt=k,
                **{method: float(y[o, i, k]) for o, method in enumerate(alone)},
            )
            for i, k in np.ndindex(n, 8)
        ]
        write(OUT / (prefix + "-retuned.csv"), rows)
        print("Recomputed singles", name, flush=True)
        _, ps, lab = build(
            name, "test", "transfer", "evaluate", reuse_calibration_words=True
        )
        prefix_inputs = start(f, ps, DEPTH)
        partners = np.array([[j for j in range(n) if j != i] for i in range(n)])
        changes = np.concatenate(
            [V[None], S[np.arange(n)[:, None], partners].transpose(1, 0, 2)]
        )
        x = tail(f, DEPTH, prefix_inputs, np.repeat(changes, 8, axis=1), lab).reshape(
            n, n, 8
        )
        rows = [
            {
                "i": i,
                "j": partners[i, a],
                "prompt": k,
                "single": float(x[0, i, k]),
                "combined": float(x[1 + a, i, k]),
            }
            for i, a, k in np.ndindex(n, n - 1, 8)
        ]
        write(OUT / (prefix + "-reused.csv"), rows)
        print("Reused labels", name, flush=True)


def analyze():
    gain = []
    reuse = []
    for name in MODELS:
        prefix = f"{name}-test-transfer"
        if not (OUT / (prefix + "-reused.csv")).exists():
            continue
        i, j, _rev, pred, M = collate(prefix)
        W = design(i, j)
        singles = read(OUT / (prefix + "-retuned.csv"))
        assert [(int(q["i"]), int(q["prompt"])) for q in singles] == list(
            np.ndindex(N, 8)
        )
        old = M["single"] > 0
        before = M["sum"] > 0

        def a(x, W=W):
            return (W @ x.mean(axis=1)) / W.sum(1)

        for k in list(singles[0])[2:]:
            binary = np.array([float(row[k]) for row in singles]).reshape(N, 8)[i] > 0
            if k == "sum":
                assert np.array_equal(old, binary)
            combined = M[k] > 0
            shared = binary & old
            from_solo = a(binary) - a(old)
            total = a(combined) - a(before)
            residual = total - from_solo
            common_delta = (a(shared & combined) - a(shared & before)) / a(shared)
            gain.append(
                dict(
                    model=name,
                    method=k,
                    single_wins=int(binary.sum() // (N - 1)),
                    standalone_total=N * 8,
                    own_losses=int((binary & ~combined).sum()),
                    own_opportunities=int(binary.sum()),
                    common=int(shared.sum()),
                    sum_lost_common=int((shared & ~before).sum()),
                    method_lost_common=int((shared & ~combined).sum()),
                    total_delta=total[0],
                    alone_delta=from_solo[0],
                    **interval(residual, "partner_delta"),
                    **interval(common_delta, "common_delta"),
                )
            )
        obs = read(OUT / (prefix + "-reused.csv"))
        assert [(int(x["i"]), int(x["j"]), int(x["prompt"])) for x in obs] == [
            (a, b, t) for a, b in zip(i, j) for t in range(8)
        ]
        margin = np.array(
            [[float(row[k]) for row in obs] for k in ("single", "combined")]
        ).reshape(2, -1, 8)
        loss = ((margin[0] > 0) & (margin[1] <= 0)).sum(1)
        old_loss = (old & ~before).sum(1)
        for k in ["cosine", "relative_norm", "clean_drop", "solo_drop", "solo"]:
            new = capture(pred[k], loss, W)
            orig = capture(pred[k], old_loss, W)
            reuse.append(
                dict(
                    model=name,
                    method=k,
                    losses=int(loss.sum()),
                    reused_rho=spearmanr(
                        pred[k], (margin[0] - margin[1]).mean(1)
                    ).statistic,
                    new_words=orig[0],
                    **interval(new, "reused"),
                    **interval(new - orig, "difference"),
                )
            )
    if gain:
        save("retuned", gain)
        save("vocabulary", reuse)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        analyze()
    else:
        for model in sys.argv[1:]:
            extra(model)
