"""Check all finite observations against the original study and report pooled errors."""

import numpy as np

from binary import CHOICES
from scale_analysis import MODELS, rows, write


def run():
    raw = rows(MODELS[1] + "-binary")
    assert len(raw) == 2880
    results = []
    for s in ["semantic", "natural"]:
        q = [r for r in raw if r["suite"] == s]
        assert len(q) == 1440
        idx = (
            [j + 48 * k for k in range(6) for j in (0, 1)]
            if s == "semantic"
            else list(range(12))
        )
        ref = {(r["block"], r["method"], r["id"]): r for r in rows(MODELS[1] + "-" + s)}
        blocks = ["8", "16", "24", "32"]
        for r in q:
            previous = ref[r["block"], r["method"], r["id"]]
            assert float(r["quadratic"]) == float(previous["specific"])
            if r["setting"] == "one" and float(r["step"]) == 1:
                assert float(r["full_step_fp32"]) >= 0
            assert float(r["joint_error"]) >= 0 and float(r["original_pairs"]) >= 0
        for side in ["one", "both"]:
            for site in ["all"] + blocks:
                for method in ["all"] + CHOICES:
                    previous = {}
                    for t in 2.0 ** -np.arange(5):
                        obs = [
                            r
                            for r in q
                            if r["setting"] == side
                            and float(r["step"]) == t
                            and (site == "all" or r["block"] == site)
                            and (method == "all" or r["method"] == method)
                        ]
                        assert sorted(int(r["id"]) for r in obs) == sorted(
                            idx
                            * (4 if site == "all" else 1)
                            * (3 if method == "all" else 1)
                        )
                        assert len(
                            {(r["id"], r["method"], r["block"]) for r in obs}
                        ) == len(obs)

                        def v(k):
                            return np.array([float(r[k]) for r in obs])

                        T = v("joint_error")
                        if t == 1 and side == "one" and method == "all":
                            assert abs(T - v("full_step_fp32")).sum() / T.sum() < 0.02
                        summary = dict(
                            suite=s,
                            setting=side,
                            block=site,
                            method=method,
                            step=t,
                            n=len(obs),
                            negative=(v("spectral") < 0).sum(),
                            target_mean=T.mean(),
                        )
                        for k in ("spectral", "original_pairs", "quadratic"):
                            e = abs(v(k) - T).sum() / T.sum()
                            assert np.isfinite(e) and e > 0
                            summary[k] = e
                            summary[k + "_power"] = (
                                np.log2(previous[k] / e) if k in previous else ""
                            )
                            previous[k] = e
                        results.append(summary)
                        if site == "all" and method == "all":
                            print(
                                s,
                                side,
                                t,
                                "relative error",
                                *(
                                    round(summary[k], 6)
                                    for k in ("spectral", "original_pairs", "quadratic")
                                ),
                                "negative",
                                summary["negative"],
                            )
    write("binary-steps", results)


if __name__ == "__main__":
    run()
