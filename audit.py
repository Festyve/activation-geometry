"""Check consistency of the released arrays and CSVs without any model access."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path("results")


def read(key):
    with (RESULTS / (key + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def audit(name):
    details = json.loads((RESULTS / (name + "-validation.json")).read_text())
    assert details["top_matches"] == details["examples"] == 8
    assert (
        max(
            details[k]
            for k in ("edited_rel_max", "clean_rel_max", "jac_rel", "cross_rel")
        )
        < 1e-3
    )
    input_ids = json.loads((RESULTS / "manifest.json").read_text())["samples"]
    geometry = read(name + "-geometry") + read(name + "-followup-geometry")
    assert len(geometry) == 204
    for r in geometry:
        normal, pair, shared, radial, raw, oblique, kyfan = [
            float(r[k])
            for k in ("normal", "pair", "shared", "radial", "raw", "oblique", "kyfan")
        ]
        assert 0 < oblique <= normal * (1 + 1e-8) and kyfan > 0
        assert np.all(
            np.diff([kyfan, normal, pair, shared, radial, raw]) >= -1e-8 * raw
        )
        if int(r["d"]) == 2:
            np.testing.assert_allclose(shared, normal, rtol=1e-7)
    corners = read(name + "-corners")
    assert len(corners) == 2304
    for r in corners:
        assert 0 < float(r["pair"]) <= float(r["shared"]) * (1 + 1e-8)
    for key in ["transfer", "followup-transfer", "replication"]:
        rows = read(name + "-" + key)
        methods = {"pca", "motion", "normal", "raw", "jac"}
        added = {"paired", "factor"}
        if key == "followup-transfer":
            methods = added
        if key == "replication":
            methods.update(added)
        subjects = range(512) if key == "replication" else range(96, 192)
        blocks = sorted({int(r["block"]) for r in rows})
        assert len(blocks) == 4 and len(rows) == 4 * len(methods) * len(subjects)
        seen = set()
        checks = {}
        for r in rows:
            m, i, d, b = r["method"], int(r["id"]), int(r["donor"]), int(r["block"])
            assert m in methods and i in subjects and d in subjects
            assert (b, i, m) not in seen
            seen.add((b, i, m))
            if key == "replication":
                assert d == (i ^ 1) and float(r["axis_replay"]) < 0.001
            else:
                assert input_ids[i]["source"] != input_ids[d]["source"]
                assert input_ids[i]["split"] == input_ids[d]["split"]
            reference = tuple(
                r[k]
                for k in [
                    "donor",
                    "clean_kl",
                    "edit_share",
                    "local_joint",
                    "tail_joint",
                ]
            )
            assert checks.setdefault((b, i), reference) == reference
            assert float(r["kl"]) >= 0 and 0 < float(r["edit_share"]) < 1.00001
            if b == blocks[-1]:
                for metric in ("err", "joint", "noise", "base"):
                    assert r["local_" + metric] == r["tail_" + metric]
        ratio = sum(float(r["tail_noise"]) for r in rows) / sum(
            float(r["tail_joint"]) for r in rows
        )
        assert ratio < 1e-5
        print(name, key, len(rows), "noise ratio %.3g" % ratio)


if __name__ == "__main__":
    for model in sys.argv[1:] or json.loads((RESULTS / "weights.json").read_text()):
        audit(model)
