"""Rebuild estimates from scalar results with NumPy only. No checkpoint access."""

import csv
import json
from pathlib import Path

import numpy as np

BASE = Path("results")
MODELS = ["Qwen2.5-7B", "Mistral-7B-v0.3"]
DRAWS = 10_000
TASKS = ["sentiment", "biology", "geography", "binding", "spatial", "comparison"]


def rows(name):
    with (BASE / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def write(name, data):
    with (BASE / ("scale-" + name + ".csv")).open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        for r in data:
            w.writerow(
                {
                    k: "%.10g" % v if isinstance(v, (float, np.floating)) else v
                    for k, v in r.items()
                }
            )


def load(suite):
    labels = []
    by_method = {}
    n = 288 if suite == "semantic" else 192
    for model in MODELS:
        root = model + "-" + suite
        first = rows(root)
        blocks = sorted({int(r["block"]) for r in first})
        assert len(blocks) == 4
        labels.extend([(model, b) for b in blocks])
        for r in first + rows(root + "-recovery") + rows(root + "-projection"):
            assert r["model"] == model
            key = r["method"]
            B = labels.index((model, int(r["block"])))
            data = by_method.setdefault(key, {})
            i = int(r["id"])
            for field in r:
                if field in ["model", "method", "block", "id"]:
                    continue
                if field not in data:
                    data[field] = np.full((len(MODELS) * 4, n), np.nan)
                assert np.isnan(data[field][B, i])
                data[field][B, i] = float(r[field])
    assert len(by_method) == 24
    for key, data in by_method.items():
        assert all(np.isfinite(v).all() for v in data.values())
        if suite == "semantic":
            data["margin_mse"] = (
                data["pred_margin"] - by_method["raw"]["joint_margin"]
            ) ** 2
    by_method["no_edit"] = dict(
        kl=by_method["raw"]["clean_kl"],
        local_err=by_method["raw"]["local_joint"],
        tail_err=by_method["raw"]["tail_joint"],
    )
    if suite == "semantic":
        by_method["no_edit"]["margin_mse"] = (
            by_method["raw"]["clean_margin"] - by_method["raw"]["joint_margin"]
        ) ** 2
    return labels, by_method


def weights(sem):
    rng = np.random.default_rng(441914 if sem else 441915)
    # Both directions of each pair share one resample count.
    # For natural text this count covers both windows per article as well.
    k, b, g = (24, 2, 6) if sem else (48, 4, 1)
    counts = np.concatenate(
        [rng.multinomial(k, np.ones(k) / k, DRAWS) for _ in range(g)], axis=1
    )
    return np.repeat(counts, b, axis=1) / (k * b * g)


def geo(x):
    return np.exp(np.log(x).mean(-1))


def interval(x):
    lo2, lo, hi, hi2 = np.quantile(x, [0.0125, 0.025, 0.975, 0.9875])
    return dict(lo=lo, hi=hi, sim_low=lo2, sim_high=hi2)


def stats(sample, suite, labels, vals, contrasts, cells):
    selection = {
        "all": slice(None),
        "earlier": np.arange(len(labels)) % 4 != 3,
        "final": np.arange(len(labels)) % 4 == 3,
    }
    for m in MODELS:
        selection[m] = np.array([q[0] == m for q in labels])
    for k, (m, b) in enumerate(labels):
        selection[m + "@" + str(b)] = [k]
    metrics = ["kl", "local_err", "tail_err"] + (
        ["margin_mse"] if suite == "semantic" else []
    )
    for key in metrics:
        X = {m: (v[key].mean(1), sample @ v[key].T) for m, v in vals.items()}
        for m, v in vals.items():
            for i, (model, b) in enumerate(labels):
                row = dict(
                    suite=suite,
                    model=model,
                    block=b,
                    method=m,
                    metric=key,
                    mean=v[key][i].mean(),
                    median=np.median(v[key][i]),
                    ratio=X[m][0][i] / X["raw"][0][i],
                    **interval(X[m][1][:, i] / X["raw"][1][:, i]),
                )
                cells.append(row)
        pairs = [(m, "raw") for m in vals if m != "raw"] + [
            ("factor", "motion"),
            ("factor", "paired"),
            ("matched", "random"),
            ("context", "single_raw"),
            ("matched", "factor"),
            ("tail_own", "tail_raw"),
            ("tail_matched", "matched"),
            ("tail_matched", "tail_raw"),
            ("tail_matched", "motion"),
            ("tail_matched", "factor"),
            ("tail_factor", "tail_raw"),
            ("binary_factor", "factor"),
            ("binary_raw", "central_raw"),
            ("binary_factor", "central_factor"),
            ("arc", "average"),
            ("arc", "ray"),
            ("arc", "distance"),
            ("arc", "ray4"),
            ("equal_energy", "factor"),
            ("arc", "factor"),
            ("factor", "pca"),
            ("raw", "pca"),
            ("matched", "pca"),
        ]
        for m, ref in pairs:
            a, z = X[m]
            c, t = X[ref]
            for subset, ind in selection.items():
                if "@" in subset:
                    continue
                ratios = a[ind] / c[ind]
                r = dict(
                    suite=suite,
                    metric=key,
                    method=m,
                    ref=ref,
                    subset=subset,
                    ratio=geo(ratios),
                    **interval(geo(z[:, ind] / t[:, ind])),
                    sites=(ratios < 1).sum(),
                    total=len(ratios),
                    individual=(vals[m][key][ind] < vals[ref][key][ind]).mean(),
                    mean=a[ind].mean(),
                    baseline=c[ind].mean(),
                )
                contrasts.append(r)


def summary(suite, labels, v, boot, checks, ratios):
    sem = suite == "semantic"
    n = 288 if sem else 192
    ids = np.arange(n)
    selections = {"all": ids}
    if sem:
        R = json.loads((BASE / "scale-prompts.json").read_text())[96:]
        for j, task in enumerate(TASKS):
            ix = ids[ids // 48 == j]
            assert all(R[i]["task"] == task for i in ix)
            selections[task] = ix
        for k in range(2, 6):
            ix = ids[np.array([r["template"] for r in R]) == k]
            selections["template" + str(k)] = ix
            selections["omit" + str(k)] = np.setdiff1d(ids, ix)
    for part, I in selections.items():
        for key in v:
            r = v[key]
            raw = v["raw"]
            A = r["kl"][:, I]
            B = raw["kl"][:, I]
            rr = dict(
                suite=suite,
                sample=part,
                method=key,
                ratio=geo(A.mean(1) / B.mean(1)),
                mean=A.mean(),
                clean=raw["clean_kl"][:, I].mean(),
                share=np.median(raw["share"][:, I]),
                individual=(A < B).mean(),
                max_component=r["max_share"][:, I].mean() if "max_share" in r else "",
                exposure=r["exposure"][:, I].mean() if "exposure" in r else "",
                mismatch=r["mismatch"][:, I].mean() if "mismatch" in r else "",
                margin_ratio="",
                margin_mae="",
            )
            if sem:
                rr.update(
                    margin_ratio=geo(
                        r["margin_mse"][:, I].mean(1) / raw["margin_mse"][:, I].mean(1)
                    ),
                    margin_mae=np.sqrt(r["margin_mse"][:, I]).mean(),
                )
            ratios.append(rr)
        if not sem:
            continue
        raw = v["raw"]
        clean = raw["clean_margin"][:, I]
        joint = raw["joint_margin"][:, I]
        null = raw["null_margin"][:, I]
        W = boot[:, I]
        # For descriptive template subsets, use the positive resample mass available.
        weights = W / np.maximum(W.sum(1, keepdims=True), 1.0e-20)
        for group, ix in (
            [("all", slice(None))]
            + [(m, np.array([x[0] == m for x in labels])) for m in MODELS]
            + [(m + "@" + str(b), [i]) for i, (m, b) in enumerate(labels)]
        ):
            if part != "all" and group != "all":
                continue
            stats = {
                "source_preferred": clean < 0,
                "gain": joint - clean,
                "null_gain": null - clean,
                "over_null": joint - null,
                "toward_donor": joint > clean,
                "toward_null": null > clean,
                "donor_preferred": joint > 0,
                "clean_pair_both": (clean < 0) & (clean[:, np.arange(len(I)) ^ 1] < 0),
            }
            for metric, a in stats.items():
                val = a[ix].mean(0)
                checks.append(
                    dict(
                        sample=part,
                        group=group,
                        metric=metric,
                        mean=val.mean(),
                        **interval(weights @ val),
                    )
                )
            source = (clean[ix] < 0).mean(0)
            change = ((clean[ix] < 0) & (joint[ix] > 0)).mean(0)
            random = ((clean[ix] < 0) & (null[ix] > 0)).mean(0)
            for metric, p in [("switch", change), ("null_switch", random)]:
                div = weights @ source
                if source.mean() > 0:
                    checks.append(
                        dict(
                            sample=part,
                            group=group,
                            metric=metric,
                            mean=p.mean() / source.mean(),
                            **interval((weights @ p)[div > 0] / div[div > 0]),
                        )
                    )


def robustness(suite, labels, v, out, mechanism):
    n = 2 if suite == "semantic" else 4
    for m, x in v.items():
        if m == "no_edit":
            continue
        for base in ["raw", "average"] if m == "arc" else ["raw"]:
            A = x["kl"]
            B = v[base]["kl"]
            data = {}
            for k, Y in [("test", A), ("ref", B)]:
                mass = Y.reshape(len(Y), -1, n).sum(2)
                sums = mass.sum(1)[:, None]
                data[k] = sums - mass
                data[k + "_concentration"] = (mass.max(1) / sums[:, 0]).max()
            influence = geo((data["test"] / data["ref"]).T)
            sort = np.argsort(np.maximum(A, B), axis=1)

            def trim(q):
                j = sort[:, : int(sort.shape[1] * (1 - q))]
                return geo(
                    np.take_along_axis(A, j, 1).mean(1)
                    / np.take_along_axis(B, j, 1).mean(1)
                )

            out.append(
                dict(
                    suite=suite,
                    method=m,
                    baseline=base,
                    drop_one_min=influence.min(),
                    drop_one_max=influence.max(),
                    max_cluster=data["test_concentration"],
                    max_cluster_ref=data["ref_concentration"],
                    trim01=trim(0.01),
                    trim05=trim(0.05),
                )
            )
        if "training" in x:
            for key in [
                "training",
                "specific",
                "downstream",
                "max_share",
                "exposure",
                "local_contrast",
                "tail_contrast",
                "norm_fourth",
            ]:
                clean = key.endswith("contrast")
                ref = (
                    v["raw"][key.replace("contrast", "err")] if clean else v["raw"][key]
                )
                base = x[key].mean(1) / ref.mean(1)
                mechanism.append(
                    dict(
                        suite=suite,
                        method=m,
                        metric=key,
                        mean=x[key].mean(),
                        ratio=geo(base) if (base > 0).all() else 0.0,
                        minimum=base.min(),
                        maximum=base.max(),
                    )
                )


def order_stats(model, suite, output):
    data = rows(model + "-" + suite + "-orders")
    for block in sorted({r["block"] for r in data}, key=int) + ["all"]:
        for key in ["length", "columns", "even"]:
            rec = [
                q
                for q in data
                if q["kind"] == key and (q["block"] == block or block == "all")
            ]
            last = None
            for step in 2.0 ** (-np.arange(7)):
                subset = [q for q in rec if float(q["step"]) == step]
                assert len(subset) == (12 if block != "all" else 48)

                def norm(field):
                    return np.linalg.norm([float(q[field]) for q in subset]) / np.sqrt(
                        len(subset)
                    )

                N = norm("norm")
                output.append(
                    dict(
                        model=model,
                        suite=suite,
                        block=block,
                        kind=key,
                        power=subset[0]["power"],
                        step=step,
                        rms=N,
                        exponent=np.log2(last / N) if last is not None else "",
                        relative_remainder=norm("remainder") / norm("leading"),
                    )
                )
                last = N


def main():
    contrasts = []
    cells = []
    checks = []
    ratios = []
    rob = []
    mech = []
    ordr = []
    for suite in ("semantic", "natural"):
        labels, vals = load(suite)
        W = weights(suite == "semantic")
        stats(W, suite, labels, vals, contrasts, cells)
        summary(suite, labels, vals, W, checks, ratios)
        robustness(suite, labels, vals, rob, mech)
        for m in MODELS:
            order_stats(m, suite, ordr)
    for name, v in zip(
        ["ratios", "cells", "effects", "tasks", "sensitivity", "mechanism", "orders"],
        [contrasts, cells, checks, ratios, rob, mech, ordr],
    ):
        write(name, v)
    for r in contrasts:
        if r["metric"] == "kl" and r["subset"] == "all" and r["ref"] == "raw":
            print(
                r["suite"],
                r["method"],
                *(round(r[k], 4) for k in ["ratio", "sim_low", "sim_high"]),
                r["sites"],
                flush=True,
            )


if __name__ == "__main__":
    main()
