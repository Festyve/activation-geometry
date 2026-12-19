"""Paired document bootstrap. All models, depths and methods share each resample."""

import csv
import sys

import numpy as np

from study import ALL, OUT, csvout

METHODS = ["pca", "jac", "motion", "raw", "normal", "paired", "factor"]
METRICS = [
    "kl",
    "local_err",
    "tail_err",
    "mismatch",
    "clean_kl",
    "local_joint",
    "tail_joint",
    "clean_mismatch",
    "edit_share",
    "tail_noise",
    "nll",
]
DRAWS = 5000


def read(path):
    with path.open() as fd:
        return list(csv.DictReader(fd))


def cube(names, replica):
    blocks = []
    store = []
    ids = np.arange(512) if replica else np.arange(96, 192)
    for n in names:
        src = ["replication"] if replica else ["transfer", "followup-transfer"]
        rows = sum([read(OUT / (n + "-" + s + ".csv")) for s in src], [])
        B = sorted({int(a["block"]) for a in rows})
        assert len(B) == 4
        values = np.full((4, len(METHODS), len(ids), len(METRICS)), np.nan)
        donors = np.full(values.shape[:3], -1)
        for row in rows:
            idx = (
                B.index(int(row["block"])),
                METHODS.index(row["method"]),
                int(row["id"]) - ids[0],
            )
            assert np.isnan(values[idx][0])
            values[idx] = [float(row[k]) for k in METRICS]
            donors[idx] = int(row["donor"])
        assert np.isfinite(values).all() and (values >= 0).all()
        assert np.all(donors == donors[0, 0])
        if replica:
            assert np.all(donors == (ids ^ 1))
        for k in ["edit_share", "local_joint", "tail_joint", "clean_kl"]:
            v = values[:, :, :, METRICS.index(k)]
            # Follow-up inference used a smaller batch of edited states.
            assert np.max(abs(v.mean(-1) / v[:, :1].mean(-1) - 1)) < 0.002
        blocks.extend((n, b) for b in B)
        store.append(values)
    return blocks, np.concatenate(store)


def weights(group):
    rng = np.random.default_rng(12715)

    def sample(n):
        return rng.multinomial(n, np.ones(n) / n, size=DRAWS) / n

    if group == "replication":
        return sample(256).repeat(2, axis=1) / 2
    w = sample(48)
    b = sample(8).repeat(6, axis=1) / 6
    if group == "wiki":
        return np.hstack([w, 0 * b])
    if group == "books":
        return np.hstack([w * 0, b])
    return np.hstack([w, b]) / 2


def compare(names, replica, cells, pooled):
    blocks, X = cube(names, replica)
    n = len(blocks)
    subsets = {
        "all": np.arange(n),
        "early": np.where(np.arange(n) % 4 != 3)[0],
        "last": np.arange(3, n, 4),
    }
    if n == 16:
        subsets.update(initial=np.arange(8), larger=np.arange(8, 16))
    for j, name in enumerate(names):
        subsets[name] = np.arange(j * 4, j * 4 + 4)
    for group in ["replication"] if replica else ["original", "wiki", "books"]:
        w = weights(group)
        avg = np.ones(X.shape[2]) / X.shape[2]
        if group == "wiki":
            avg[:48] *= 2
            avg[48:] = 0
        if group == "books":
            avg[:48] = 0
            avg[48:] *= 2
        vals = np.einsum("bpdm,d->bpm", X, avg)
        for index, (name, depth) in enumerate(blocks):
            for j, method in enumerate(METHODS):
                a = dict(zip(METRICS, vals[index, j]))
                cells.append(
                    dict(
                        group=group,
                        model=name,
                        block=depth,
                        method=method,
                        **a,
                        local_rel=a["local_err"] / a["local_joint"],
                        tail_rel=a["tail_err"] / a["tail_joint"],
                        kl_rel=a["kl"] / a["clean_kl"],
                        noise_rel=a["tail_noise"] / a["tail_joint"],
                    )
                )
        for k, key in enumerate(METRICS[:4]):
            boot = X[:, :, :, k] @ w.T
            for main in ["normal", "paired", "factor", "raw", "jac", "motion"]:
                u = METHODS.index(main)
                for other in METHODS if main in ["normal", "paired"] else ["pca"]:
                    if main == other:
                        continue
                    v = METHODS.index(other)
                    if key == "mismatch":
                        val = vals[:, u, k] - vals[:, v, k]
                        dist = boot[:, u] - boot[:, v]
                        inv = lambda x: x
                    else:
                        val = np.log(vals[:, u, k] / vals[:, v, k])
                        dist = np.log(boot[:, u] / boot[:, v])
                        inv = np.exp
                    for subset, ix in subsets.items():
                        est = inv(val[ix].mean())
                        low, high = np.quantile(inv(dist[ix].mean(0)), [0.025, 0.975])
                        pooled.append(
                            dict(
                                group=group,
                                subset=subset,
                                key=key,
                                method=main,
                                baseline=other,
                                estimate=est,
                                lo=low,
                                hi=high,
                                wins=int(sum(val[ix] < 0)),
                                sites=len(ix),
                            )
                        )
                    if key == "kl" and other == "pca":
                        for j, (name, block) in enumerate(blocks):
                            low, high = np.quantile(inv(dist[j]), [0.025, 0.975])
                            pooled.append(
                                dict(
                                    group=group,
                                    subset=name + "@" + str(block),
                                    key=key,
                                    method=main,
                                    baseline=other,
                                    estimate=inv(val[j]),
                                    lo=low,
                                    hi=high,
                                    wins=int(val[j] < 0),
                                    sites=1,
                                )
                            )


def geometry(names):
    out = []
    for name in names:
        C = read(OUT / (name + "-corners.csv"))
        S = read(OUT / (name + "-stability.csv"))
        G = read(OUT / (name + "-geometry.csv"))
        for b in sorted({int(row["block"]) for row in G}):
            for d in [2, 4, 8]:
                sel = [r for r in S if int(r["block"]) == b and int(r["d"]) == d]
                m = np.array([float(r["mean_cos2"]) for r in sel])
                mat = [
                    r
                    for r in G
                    if int(r["block"]) == b
                    and int(r["d"]) == d
                    and r["split"] != "train"
                ]

                def mean(k, method="normal"):
                    return np.mean([float(r[k]) for r in mat if r["method"] == method])

                row = dict(
                    model=name,
                    block=b,
                    d=d,
                    alignment=np.median(m),
                    alignment_p05=np.quantile(m, 0.05),
                    worst_axis=np.median([float(r["min_cos2"]) for r in sel]),
                    normal_over_pca=mean("normal") / mean("normal", "pca"),
                    normal_over_raw=mean("normal") / mean("normal", "raw"),
                    normal_over_haar=mean("normal") / mean("haar"),
                    shared_over_pair=mean("shared") / mean("pair"),
                    pair_over_normal=mean("pair") / mean("normal"),
                    least_eigenvalue_ratio=min(float(r["min_rel"]) for r in mat),
                )
                out.append(row)
    csvout("geometry-summary", out)
    corner = []
    for name in names:
        C = read(OUT / (name + "-corners.csv"))
        for b in sorted({int(row["block"]) for row in C}):
            for method in ["pca", "normal"]:
                for step in [0.001, 0.1, 1.0]:
                    sel = [
                        r
                        for r in C
                        if int(r["block"]) == b
                        and r["method"] == method
                        and float(r["step_sd"]) == step
                    ]
                    assert len(sel) == 96

                    def get(k):
                        return np.array([float(r[k]) for r in sel])

                    corner.append(
                        dict(
                            model=name,
                            block=b,
                            method=method,
                            step=step,
                            median_abs_rel=np.median(
                                abs(get("shared") / get("shared_limit") - 1)
                            ),
                            shared_over_pair=get("shared").mean() / get("pair").mean(),
                            active=int(get("active").sum()),
                        )
                    )
    csvout("corner-summary", corner)


def analyze(names):
    cells = []
    pooled = []
    for replica in [True, False]:
        compare(names, replica, cells, pooled)
    csvout("cells", cells)
    csvout("contrasts", pooled)
    geometry(names)
    for a in pooled:
        if (
            a["group"] == "replication"
            and a["subset"] in ["all", "larger"]
            and a["baseline"] == "pca"
            and a["key"] == "kl"
        ):
            print(
                a["subset"],
                a["method"],
                *[round(a[k], 4) for k in ["estimate", "lo", "hi", "wins"]],
            )


if __name__ == "__main__":
    analyze(sys.argv[1:] or ALL)
