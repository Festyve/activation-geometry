"""Recompute tables from the released CSVs without model weights or torch."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

OUT = Path("results/interference")
MODELS = ("Qwen2.5-0.5B", "SmolLM2-1.7B")
N = 24


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collate(prefix):
    fore = read(OUT / (prefix + "-forecast.csv"))
    obs = read(OUT / (prefix + "-margins.csv"))
    i, j = np.where(~np.eye(N, dtype=bool))
    assert [(int(x["i"]), int(x["j"])) for x in fore] == list(zip(i, j))
    assert [(int(x["i"]), int(x["j"]), int(x["prompt"])) for x in obs] == [
        (a, b, t) for a, b in zip(i, j) for t in range(8)
    ]
    scores = {k: np.array([float(x[k]) for x in fore]) for k in list(fore[0])[4:]}
    margins = {
        k: np.array([float(x[k]) for x in obs]).reshape(-1, 8) for k in list(obs[0])[3:]
    }
    for key in ["baseline", "single"]:
        # A reused reference may differ by float roundoff, never by outcome.
        assert (np.ptp(margins[key].reshape(N, N - 1, 8), axis=1) < 1e-4).all()
    assert all(np.isfinite(v).all() for v in [*scores.values(), *margins.values()])
    rev = np.lexsort((i, j))
    assert np.array_equal(j[rev], i) and np.array_equal(i[rev], j)
    return i, j, rev, scores, margins


def design(i, j):
    freq = np.vstack(
        [
            np.ones(N),
            1 - np.eye(N),
            np.random.default_rng(91208).multinomial(N, np.full(N, 1 / N), size=5000),
        ]
    )
    return freq[:, i] * freq[:, j]


def interval(z, key):
    a, b = np.nanquantile(z[N + 1 :], [0.025, 0.975])
    return {
        key: z[0],
        key + "_lo": a,
        key + "_hi": b,
        key + "_omit_min": np.nanmin(z[1 : N + 1]),
        key + "_omit_max": np.nanmax(z[1 : N + 1]),
    }


def capture(risk, loss, W):
    # Rank whole tied groups together and fractionally include the cutoff group.
    idx = np.argsort(-risk)
    start = np.r_[0, np.where(np.diff(risk[idx]) != 0)[0] + 1]
    weights = W[:, idx]
    mass = np.add.reduceat(weights, start, axis=1)
    bad = np.add.reduceat(weights * loss[idx], start, axis=1)
    left = 0.25 * mass.sum(1, keepdims=True) - np.cumsum(mass, axis=1) + mass
    keep = np.clip(left / np.maximum(mass, 1), 0, 1)
    num = np.sum(keep * bad, axis=1)
    return np.divide(num, bad.sum(1), out=np.full(len(W), np.nan), where=bad.sum(1) > 0)


def screen(meta, i, j, rev, risk, margins, W):
    lost = ((margins["single"] > 0) & (margins["sum"] <= 0)).sum(1)
    damage = (margins["single"] - margins["sum"]).mean(1)
    cap = {k: capture(x, lost, W) for k, x in risk.items()}
    out = []
    for key, score in risk.items():
        h = i < j
        pair = capture((score + score[rev])[h], (lost + lost[rev])[h], W[:1, h])[0]
        by_recipient = (
            sum(
                capture(score[i == r], lost[i == r], W[:1, i == r])[0]
                * lost[i == r].sum()
                for r in range(N)
                if lost[i == r].sum()
            )
            / lost.sum()
        )
        out.append(
            dict(
                **meta,
                method=key,
                losses=int(lost.sum()),
                affected_directions=int((lost > 0).sum()),
                affected_pairs=int(((lost + lost[rev])[h] > 0).sum()),
                **interval(cap[key], "capture"),
                within_recipient=by_recipient,
                unordered=pair,
                rank_losses=spearmanr(score, lost).statistic,
                rank_margin=spearmanr(score, damage).statistic,
                **interval(cap["solo_drop"] - cap[key], "primary_minus_method"),
            )
        )
    return out


def intervention(meta, rev, M, W):
    ok = {k: a > 0 for k, a in M.items()}
    single = ok["single"]
    prev = single & ~ok["sum"]
    drop = {k: (single & ~x).sum(1) for k, x in ok.items()}
    denom = W.sum(1)

    def mean(val):
        return (W @ val) / denom

    def both(x):
        p = x.mean(-1)
        return mean(p * p[rev])

    joint = {k: both(x) for k, x in ok.items()}
    out = []
    for key, x in ok.items():
        lost = single & ~x
        saved = prev & x
        new = lost & ok["sum"]
        assert int(lost.sum()) == int(prev.sum() - saved.sum() + new.sum())
        frac = 1 - mean(drop[key]) / mean(drop["sum"])
        out.append(
            dict(
                **meta,
                method=key,
                wins=int(x.sum()),
                total=int(x.size),
                singleton_wins=int(single.sum()),
                additional_losses=int(lost.sum()),
                rescued=int(saved.sum()),
                introduced=int(new.sum()),
                **interval(frac, "net_prevented"),
                preference_rate=x.mean(),
                **interval(joint[key], "both"),
                **interval(joint[key] - joint["sum"], "both_minus_sum"),
                **interval(joint["solo"] - joint[key], "solo_minus_method"),
                **interval(joint["gradient"] - joint[key], "gradient_minus_method"),
            )
        )
    return out


def collateral(meta, path):
    rows = read(path)
    out = []
    groups = {}
    for r in rows:
        groups.setdefault(r["method"], []).append(r)
    ref = [(r["i"], r["j"], r["article"]) for r in groups["sum"]]
    assert len(ref) == N * (N - 1) and len(set(ref)) == len(ref)
    for k, g in groups.items():
        assert [(r["i"], r["j"], r["article"]) for r in g] == ref
        out.append(
            dict(
                **meta,
                method=k,
                count=len(g),
                mean_kl=np.mean([float(r["kl"]) for r in g]),
                top_changes=sum(int(r["top_changed"]) for r in g),
                mean_delta_nll=np.mean([float(r["delta_nll"]) for r in g]),
            )
        )
    return out


def main():
    pred, repair, text = [], [], []
    for name in MODELS:
        for panel in ("transfer", "repeat"):
            prefix = f"{name}-test-{panel}"
            meta = {"model": name, "panel": panel}
            if not (OUT / (prefix + "-margins.csv")).exists():
                continue
            i, j, rev, scores, obs = collate(prefix)
            W = design(i, j)
            pred.extend(screen(meta, i, j, rev, scores, obs, W))
            repair.extend(intervention(meta, rev, obs, W))
            if (OUT / (prefix + "-text.csv")).exists():
                text.extend(collateral(meta, OUT / (prefix + "-text.csv")))
            print(prefix, flush=True)
    for key, rows in [
        ("prediction", pred),
        ("prevention", repair),
        ("collateral", text),
    ]:
        if rows:
            save(key, rows)


if __name__ == "__main__":
    main()
