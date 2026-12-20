"""Exploratory checks motivated by Qwen. Every published mean keeps the original sample."""

from itertools import permutations

import numpy as np

import scale_analysis as a


def run():
    overlap = []
    stress = []
    decisions = []
    for suite in ["semantic", "natural"]:
        labels, data = a.load(suite)
        raw = data["raw"]
        w = a.weights(suite == "semantic")
        for key, series in data.items():
            if "mismatch" not in series and key != "no_edit":
                continue
            baseline = key == "no_edit"
            top = raw["clean_mismatch"] if baseline else series["mismatch"]
            for group, ix in [("all", slice(None))] + [
                (m, np.array([v[0] == m for v in labels])) for m in a.MODELS
            ]:
                row = dict(
                    suite=suite,
                    group=group,
                    method=key,
                    n=top[ix].size,
                    top_errors=int(top[ix].sum()),
                    preference_errors="",
                    initially_correct="",
                    switch_errors="",
                    margin_mae="",
                )
                if suite == "semantic":
                    actual = raw["joint_margin"][ix]
                    pred = (
                        raw["clean_margin"][ix]
                        if baseline
                        else series["pred_margin"][ix]
                    )
                    chosen = raw["clean_margin"][ix] < 0
                    wrong = (pred > 0) != (actual > 0)
                    row.update(
                        preference_errors=int(wrong.sum()),
                        initially_correct=int(chosen.sum()),
                        switch_errors=int((wrong & chosen).sum()),
                        margin_mae=abs(pred - actual).mean(),
                    )
                decisions.append(row)
        for m in a.MODELS:
            path = a.BASE / (m + "-" + suite + "-splits.npz")
            with np.load(path, allow_pickle=False) as q:
                for model, b in labels:
                    if model != m:
                        continue
                    frames = q["b" + str(b) + "_frames"]
                    f = dict(
                        zip(
                            (
                                "pca",
                                "raw",
                                "motion",
                                "paired",
                                "factor",
                                "tail_raw",
                                "tail_factor",
                            ),
                            frames,
                            strict=True,
                        )
                    )
                    for k, ref in [
                        ("factor", "motion"),
                        ("raw", "motion"),
                        ("factor", "raw"),
                        ("tail_factor", "factor"),
                        ("paired", "factor"),
                    ]:
                        dot = (f[k].T @ f[ref]) ** 2
                        score = max(
                            np.mean(dot[np.arange(4), list(p)])
                            for p in permutations(range(4))
                        )
                        overlap.append(
                            dict(
                                suite=suite,
                                model=m,
                                block=b,
                                method=k,
                                ref=ref,
                                matched_squared_cosine=score,
                            )
                        )
        values = raw["max_share"]
        cuts = np.median(values, axis=1, keepdims=True)
        groups = {
            "less_concentrated": values <= cuts,
            "more_concentrated": values > cuts,
        }
        if suite == "semantic":
            clean = raw["clean_margin"]
            groups["both_correct"] = (clean < 0) & (
                clean[:, np.arange(clean.shape[1]) ^ 1] < 0
            )
        for group, mask in groups.items():
            for field in ["kl"] + (["margin_mse"] if suite == "semantic" else []):
                for key, ref in [
                    ("factor", "raw"),
                    ("motion", "raw"),
                    ("factor", "motion"),
                    ("matched", "raw"),
                    ("tail_matched", "raw"),
                    ("tail_matched", "matched"),
                ]:
                    r = mask * data[key][field]
                    s = mask * data[ref][field]
                    ratio = r.sum(1) / s.sum(1)
                    x = a.geo((w @ r.T) / (w @ s.T))
                    assert np.isfinite(x).all()
                    stress.append(
                        dict(
                            suite=suite,
                            subgroup=group,
                            metric=field,
                            method=key,
                            ref=ref,
                            n=mask.sum(),
                            ratio=a.geo(ratio),
                            lo=np.quantile(x, 0.025),
                            hi=np.quantile(x, 0.975),
                            sites=(ratio < 1).sum(),
                        )
                    )
    a.write("alignment", overlap)
    a.write("subgroups", stress)
    a.write("decisions", decisions)


if __name__ == "__main__":
    run()
