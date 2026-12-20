"""Independent point-estimate checks from the released rows, without MLX."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .run import arms, settings

ROOT = Path("results/behavior")


def data(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def close(a, b):
    if b is None:
        assert np.isnan(a)
    else:
        assert abs(a - b) < 1e-6, (a, b)


def check(model, ds):
    report = data("summary")["cells"][model + "-" + ds]
    forecast = data(model + "-forecast")
    pre = [v for v in forecast["calibration"] if v["dataset"] == ds]
    cases = [v for v in data(model + "-observations")["rows"] if v["dataset"] == ds]
    assert len(cases) == 36 and len(pre) == 18 and forecast["settings"] == settings()
    with (ROOT / (model + "-scores.csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2448
    scans = {(r["key"], r["arm"]): int(r["disclaimer"]) for r in rows}
    assert len(scans) == len(rows)
    order = arms()[2::2]
    d = []
    for label in order:
        d.append(
            sum(
                scans[x["key"], label] - scans[x["key"], label[:-1] + "-"]
                for x in cases
            )
        )
    np.testing.assert_allclose(np.asarray(d) / 72, report["observed_free"])
    target = report["tests"]
    tables = []
    for i in range(4):
        mc = []
        for a in range(2, 34, 2):
            mc.append(sum(r["margins"][i][a] - r["margins"][i][a + 1] for r in cases))
        np.testing.assert_allclose(np.asarray(mc) / 72, report["observed_forced"][i])

        def compute(printed, scored, assignment=i % 2):
            return [
                sum(r["forecasts"][2 * printed + assignment][scored][j] for r in pre)
                for j in range(16)
            ]

        me = int(i >= 2)
        alt = 1 - me
        p = compute(me, me)
        tables.append(
            [
                spearmanr(q, mc).statistic
                for q in [p, compute(alt, me), compute(me, alt), compute(alt, alt)]
            ]
            + [spearmanr(p, d).statistic]
        )
    both, output, display, neither, free = np.mean(tables, axis=0)
    for k, v in zip(
        ["mc_both", "mc_output", "mc_input", "mc_neither", "mc_gap", "free_single"],
        [both, output, display, neither, output - display, free],
        strict=True,
    ):
        close(v, target[k]["estimate"])
    close(
        spearmanr(d, forecast["probes"][ds]["hidden"]).statistic,
        target["free_hidden"]["estimate"],
    )
    bound = data(model + "-ceilings")[ds]["all"]["ties_allowed"]
    assert abs(free) <= bound + 1e-6
    assert all(
        len(x["generations"]) == 34
        and all(len(z["sha256"]) == 64 for z in x["generations"])
        for x in cases
    )
    print(model, ds, "verified raw forced and free estimates")


def three(model):
    rows = data(model + "-native")["rows"]
    assert len(rows) == 36
    s = data("native-summary")[model]
    y = []
    for i in range(1, 9):
        delta = []
        for r in rows:
            a = r["logits"][i]
            z = [x - max(m, n) for x, m, n in a]
            delta.append([z[j] - z[j + 1] for j in range(2, 34, 2)])
        y.append(np.mean(delta, axis=0) * 0.5)
    np.testing.assert_allclose(y, s["all_effects"][1:])
    letter = np.mean([spearmanr(y[i], y[i + 1]).statistic for i in [0, 2, 4, 6]])
    position = np.mean([spearmanr(y[i], y[i + 4]).statistic for i in range(4)])
    close(position - letter, s["margin"]["position_minus_letter"]["estimate"])
    print(model, "verified three-way layout comparison")


if __name__ == "__main__":
    for model in ("qwen", "mistral"):
        for ds in ("squad", "bbq"):
            check(model, ds)
        three(model)
