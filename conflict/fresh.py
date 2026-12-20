"""Exploratory vocabulary C. No C data enter the forecasts."""

import sys

import numpy as np
from scipy.stats import spearmanr

from .report import MODELS, capture, collate, design, interval, intervention, save


def compute_b(name):
    from engine import Weights

    from .calibrate import DEPTH, cache
    from .forward import start, tail
    from .library import build

    with np.load(cache(name, "test", "transfer")) as table:
        v = table["V"]
    n, m = v.shape
    with Weights(name) as f:
        _, ps, lab = build(
            name, "test", "transfer", "calibrate", diagnostic_test_words=True
        )
        d = np.repeat(np.stack([v * 0, v]), 8, axis=1)
        scores, g = tail(f, DEPTH, start(f, ps, DEPTH), d, lab, grad=True)
        r = f.head[lab].float().numpy()
        np.savez(
            cache(name, "test", "second"),
            scores=scores.reshape(2, n, 8),
            G=g.reshape(2, n, 8, m),
            W=(r[:, 0] - r[:, 1]).reshape(n, 8, m),
        )
    print("Second set ready", name, flush=True)


def build_forecast(name):
    from .calibrate import cache
    from .compose import repair
    from .forward import unit

    with (
        np.load(cache(name, "test", "transfer")) as a,
        np.load(cache(name, "test", "second")) as b,
    ):
        names = a["names"]
        v = a["V"].astype(float)
        ga, gb = a["G"][1].astype(float), b["G"][1].astype(float)
        raw = np.concatenate([a["W"], b["W"]], axis=1).astype(float)
        clean = np.concatenate([a["G"][0], b["G"][0]], axis=1).astype(float)
        s = np.concatenate([a["scores"][1], b["scores"][1]], axis=1).astype(float)
    pool = np.concatenate([ga, gb], axis=1)
    basis = np.linalg.qr(raw[:, ::2].transpose(0, 2, 1), mode="reduced")[0]
    null = pool - (pool @ basis) @ basis.transpose(0, 2, 1)
    assert abs(null @ raw.transpose(0, 2, 1)).max() < 1e-6
    alt = (np.arange(8) // 2) % 2 == 0
    vlen = np.linalg.norm(v, axis=1, keepdims=True)
    total = v[:, None] + v[None]
    norm = np.linalg.norm(total, axis=-1, keepdims=True)

    def share(w):
        return (unit(w) * norm).astype("f")

    def own(g):
        w = unit(g) * vlen
        return share(w[:, None] + w[None])

    gradients = {
        "A": ga,
        "B": gb,
        "mix1": np.where(alt[None, :, None], ga, gb),
        "mix2": np.where(alt[None, :, None], gb, ga),
        "pool": pool,
        "projected": null,
    }
    scores = {k: -g.mean(1) @ v.T for k, g in gradients.items()}
    scores.update(
        cosine=-unit(v) @ unit(v).T,
        relative_norm=vlen.T / vlen,
        readout=-unit(raw.mean(1)) @ unit(v).T,
    )
    edits = {"sum": total.astype("f")}
    for k, g in [("original", ga), ("solo", pool), ("projected", null)]:
        dv = np.einsum("itd,jd->ijt", g, v, optimize=True)
        corrected, u, _ = repair(total, v, g, dv, s[:, : g.shape[1]])
        edits[k] = share(corrected)
        if k == "solo":
            e = unit(total)
            d = (corrected * e).sum(-1, keepdims=True)
            b = np.linalg.norm(corrected - d * e, axis=-1, keepdims=True)
            y = u[:, None] + u[None]
            tangent = unit(y - (y * e).sum(-1, keepdims=True) * e)
            edits["equal_angle"] = share(d * e + b * tangent)
            edits["independent"] = own(v + 0.1 * vlen * u)
    edits["gradient"] = own(pool.mean(1))
    edits["blend"] = own(unit(v) + unit(clean.mean(1)))
    for z in edits.values():
        assert np.allclose(z, z.transpose(1, 0, 2), atol=1e-5)
        assert np.allclose(np.linalg.norm(z, axis=-1), norm[:, :, 0], rtol=1e-5)
    rows = [
        dict(
            i=i,
            j=j,
            recipient=names[i],
            partner=names[j],
            **{k: float(x[i, j]) for k, x in scores.items()},
        )
        for i in range(len(v))
        for j in range(len(v))
        if i != j
    ]
    return rows, edits, v.astype("f")


def analyze():
    from .report import OUT, collateral

    side = []
    screen = []
    repair_rows = []
    for name in MODELS:
        i, j, rev, pred, M = collate(f"{name}-test-fresh")
        art = OUT / f"{name}-test-fresh-text.csv"
        if art.exists():
            side.extend(collateral({"model": name, "panel": "fresh"}, art))
        W = design(i, j)
        loss = ((M["single"] > 0) & (M["sum"] <= 0)).sum(-1)
        drop = (M["single"] - M["sum"]).mean(-1)
        cap = {k: capture(x, loss, W) for k, x in pred.items()}
        avg = (cap["A"] + cap["B"]) / 2
        cap["single_average"] = avg
        cap["mixed_average"] = (cap["mix1"] + cap["mix2"]) / 2
        for k, x in cap.items():
            screen.append(
                dict(
                    model=name,
                    method=k,
                    losses=loss.sum(),
                    **interval(x, "capture"),
                    **interval(x - avg, "delta_vs_single_average"),
                    margin_rho=spearmanr(pred[k], drop).statistic if k in pred else "",
                )
            )
        repair_rows.extend(intervention({"model": name, "panel": "fresh"}, rev, M, W))
    save("fresh-prediction", screen)
    save("fresh-prevention", repair_rows)
    if side:
        save("fresh-collateral", side)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        analyze()
    else:
        from .measure import freeze, measure

        for name in sys.argv[2:]:
            if sys.argv[1] == "freeze":
                compute_b(name)
                freeze(name, "test", "fresh")
            else:
                assert sys.argv[1] == "measure"
                measure(name, "test", "fresh")
