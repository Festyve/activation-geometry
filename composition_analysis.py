"""Check two-question splits, score predictions and resample scenario quartets."""

import json

import numpy as np

from composition_data import scenarios
from scale_analysis import BASE, MODELS, geo, rows, write

METHODS = ["pca", "raw", "motion", "factor", "tail_raw", "matched", "tail_matched"]
NAMES = ["clean", "joint", "random", "own", "other", "two"] + METHODS
DEPTH = [8, 16, 24, 32]


def audit():
    prompts = scenarios()
    assert prompts == json.loads((BASE / "composition-prompts.json").read_text())
    blocks = rows("composition-checks")
    assert [int(q["block"]) for q in blocks] == DEPTH
    for q in blocks:
        assert max(float(q[k]) for k in q if k != "block") < 0.0002
    for i in range(0, 192, 32):
        assert len(set(p["combination"] for p in prompts[i : i + 32])) == 1
        assert len(set(p["scenario"] for p in prompts[i : i + 32])) == 8
    with (
        np.load(BASE / "composition-splits.npz", allow_pickle=False) as S,
        np.load(BASE / (MODELS[1] + "-semantic-splits.npz"), allow_pickle=False) as M,
    ):
        for depth in DEPTH:
            stem = f"b{depth}_"
            x = S[stem + "edits"]
            assert x.shape == (33, 192, 4)
            z = x[1]
            np.testing.assert_allclose(x[0], 0)
            np.testing.assert_allclose(z, x[3] + x[4])
            np.testing.assert_allclose(x[3], x[4, np.arange(192) ^ 2])
            np.testing.assert_allclose(z, z[np.arange(192) ^ 2])
            np.testing.assert_allclose(z, -z[np.arange(192) ^ 1])
            np.testing.assert_allclose(
                np.linalg.norm(x[2], axis=1), np.linalg.norm(z, axis=1)
            )
            D = x[5:].reshape(7, 4, 192, 4).transpose(0, 2, 3, 1)
            np.testing.assert_allclose(
                D.sum(-1), np.repeat(z[None], 7, axis=0), atol=1e-9
            )
            for ix, U in enumerate(M[stem + "frames"][[0, 1, 2, 4, 5]]):
                np.testing.assert_allclose(D[ix], U * (z @ U)[:, None, :], atol=1e-10)
            for k in (5, 6):
                np.testing.assert_allclose(
                    D[k].swapaxes(1, 2) @ D[k], D[1].swapaxes(1, 2) @ D[1], atol=1e-7
                )
    obs = rows("composition-scores")
    assert len(obs) == 4 * 192 * len(NAMES)
    arrays = {
        name: {k: np.full((4, 192), np.nan) for k in ("kl", "margin", "different_top")}
        for name in NAMES
    }
    for q in obs:
        i, j = DEPTH.index(int(q["block"])), int(q["id"])
        for k, a in arrays[q["method"]].items():
            assert np.isnan(a[i, j])
            a[i, j] = float(q[k])
    for name, r in arrays.items():
        assert all(np.isfinite(a).all() for a in r.values())
        assert r["kl"].min() >= -1e-12
        assert np.isin(r["different_top"], [0.0, 1.0]).all()
        if name == "joint":
            assert not r["kl"].any() and not r["different_top"].any()
    return arrays


def bootstrap():
    rng = np.random.default_rng(99403)
    q = np.hstack([rng.multinomial(8, np.ones(8) / 8, 10000) for _ in range(6)])
    return np.repeat(q, 4, axis=1) / 192


def report():
    obs = audit()
    weights = bootstrap()
    joint = obs["joint"]["margin"]
    clean = obs["clean"]["margin"]
    truth = joint - clean
    answers = []
    cells = []
    ratios = []

    def summary(a):
        lo, hi = np.quantile(a, [0.025, 0.975])
        return dict(lo=lo, hi=hi)

    def both(mask):
        return mask & mask[:, np.arange(192) ^ 2]

    for label, ix in [("all", slice(None))] + [
        (str(b), [i]) for i, b in enumerate(DEPTH)
    ]:

        def record(k, v, cond=None):
            den = np.ones_like(v) if cond is None else cond
            a = (v[ix] * den[ix]).mean(0)
            d = den[ix].mean(0)
            r = weights @ d
            y = (weights @ a)[r > 0] / r[r > 0]
            answers.append(
                dict(block=label, metric=k, mean=a.mean() / d.mean(), **summary(y))
            )

        record("clean_preferred", clean < 0)
        record("both_clean", both(clean < 0))
        for k in ("joint", "random", "own", "other"):
            m = obs[k]["margin"]
            record(k + "_gain", m - clean)
            record(k + "_switch", m > 0, clean < 0)
            record(k + "_both_gains", both(m > clean))
            record(k + "_both_switch", both(m > 0), both(clean < 0))
        record("joint_over_random", truth - (obs["random"]["margin"] - clean))
        record("joint_over_own", truth - (obs["own"]["margin"] - clean))
    for k, r in obs.items():
        v = r["margin"] - joint
        r["margin_mse"] = v * v
        for label, ix in [("all", slice(None))] + [
            (str(b), [i]) for i, b in enumerate(DEPTH)
        ]:
            cells.append(
                dict(
                    block=label,
                    method=k,
                    n=joint[ix].size,
                    kl=r["kl"][ix].mean(),
                    margin_mae=abs(v[ix]).mean(),
                    margin_mse=(v[ix] ** 2).mean(),
                    preference_errors=((r["margin"][ix] > 0) != (joint[ix] > 0)).sum(),
                    top_errors=int(r["different_top"][ix].sum()),
                )
            )
    for field in ("kl", "margin_mse"):
        Y = {
            k: (x[field].mean(1), weights @ x[field].T)
            for k, x in obs.items()
            if k != "joint"
        }
        for k, ref in (
            [(k, "raw") for k in Y if k != "raw"]
            + [
                ("tail_matched", k)
                for k in ["motion", "matched", "tail_raw", "two", "factor"]
            ]
            + [("factor", "motion")]
        ):
            a, u = Y[k]
            b, v = Y[ref]
            r = geo(a / b)
            ratios.append(
                dict(
                    metric=field,
                    method=k,
                    ref=ref,
                    ratio=r,
                    **summary(geo(u / v)),
                    sites=(a < b).sum(),
                    individual=(obs[k][field] < obs[ref][field]).mean(),
                )
            )
    # Added after scoring. Keep all methods, prompts and sites in the planned totals.
    sensitivity = []
    labels = np.array([p["combination"] for p in scenarios()])
    for k in ["raw", "motion", "matched", "tail_raw", "two", "factor"]:
        x = obs["tail_matched"]["kl"]
        y = obs[k]["kl"]

        def relative(i):
            return geo(x[:, i].sum(1) / y[:, i].sum(1))

        for unit, groups in [
            ("scenario", np.arange(192) // 4),
            ("combination", labels),
            ("version", np.arange(192) % 2),
        ]:
            omit = np.array([relative(groups != g) for g in np.unique(groups)])
            only = np.array([relative(groups == g) for g in np.unique(groups)])
            sensitivity.append(
                dict(
                    ref=k,
                    unit=unit,
                    n=len(only),
                    minimum_without=omit.min(),
                    maximum_without=omit.max(),
                    minimum_only=only.min(),
                    maximum_only=only.max(),
                    wins=int((only < 1).sum()),
                )
            )
    write("composition-sensitivity", sensitivity)
    for stem, group in [
        ("composition-ratios", ratios),
        ("composition-effects", answers),
        ("composition-cells", cells),
    ]:
        write(stem, group)
    print(
        "Verified",
        len(obs) * 4 * 192,
        "sets of scores including clean, joint, two single changes and random controls",
    )
    for record in ratios:
        if record["metric"] == "kl":
            print(
                record["method"],
                record["ref"],
                *(round(record[k], 4) for k in ["ratio", "lo", "hi"]),
            )
    for record in answers:
        if record["block"] == "all":
            print(record["metric"], round(record["mean"], 4))


if __name__ == "__main__":
    report()
