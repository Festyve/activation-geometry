"""README graphic from the paired comparisons. No fitted values in the plotting code."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


def read(name):
    with Path("results", name + ".csv").open() as fd:
        return list(csv.DictReader(fd))


def draw():
    cells = [r for r in read("cells") if r["group"] == "replication"]
    data = [
        a
        for a in read("contrasts")
        if a["group"] == "replication" and a["key"] == "kl" and a["baseline"] == "pca"
    ]
    models = list(dict.fromkeys(r["model"] for r in cells))
    keys = ["normal", "raw", "motion", "jac", "paired", "factor"]
    labels = [
        "Normal curvature",
        "Raw curvature",
        "Motion only",
        "Jacobian",
        "Paired",
        "Factorized",
    ]
    ink = "#162f3b"
    teal = "#00685e"
    muted = "#43606f"
    cm = LinearSegmentedColormap.from_list(
        "performance", ["#006659", "#e8f4ee", "#f6f6f5", "#fbe4da", "#ab3d1e"]
    )
    norm = TwoSlopeNorm(vmin=-1.8, vcenter=0, vmax=1.8)
    f = plt.figure(figsize=(12.2, 5.8), facecolor="white")
    grid = f.add_gridspec(
        ncols=2,
        width_ratios=[1.25, 1],
        left=0.165,
        right=0.97,
        bottom=0.19,
        top=0.74,
        wspace=0.21,
    )
    a = f.add_subplot(grid[0])
    f.text(
        0.04,
        0.90,
        "How well do separate activation edits predict a joint edit?",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    f.text(
        0.04,
        0.837,
        "Next-token KL relative to PCA on 512 articles. Lower is better. Rotations were fixed before the replication.",
        size=10.3,
        color=muted,
    )
    z = []
    names = []
    for n in models:
        for block in sorted({int(r["block"]) for r in cells if r["model"] == n}):

            def value(k):
                return float(
                    next(
                        c["kl"]
                        for c in cells
                        if c["model"] == n
                        and int(c["block"]) == block
                        and c["method"] == k
                    )
                )

            z.append(
                [
                    value("normal") / value("pca"),
                    value("paired") / value("pca"),
                    value("factor") / value("pca"),
                ]
            )
            names.append(
                n.replace("Qwen2.5-", "Qwen ").replace("SmolLM2-", "SmolLM2 ")
                + "    "
                + str(block)
            )
    a.imshow(np.log2(z), norm=norm, cmap=cm, aspect="auto")
    a.set_yticks(np.arange(len(z)), names, fontsize=8.8, color=ink)
    a.set_xticks(
        np.arange(3),
        ["Normal curvature", "Paired", "Factorized"],
        fontsize=9.5,
        color=ink,
    )
    a.xaxis.tick_top()
    a.tick_params(axis="both", length=0, pad=6)
    for j in range(4, len(z), 4):
        a.axhline(j - 0.5, color="white", lw=2)
    for j in [0.5, 1.5]:
        a.axvline(j, color="white", lw=1)
    for i, row in enumerate(z):
        for j, v in enumerate(row):
            a.text(
                j,
                i,
                f"{v:.3f}",
                va="center",
                ha="center",
                fontsize=8.4,
                color="white" if abs(np.log2(v)) > 1.54 else ink,
            )
    for s in a.spines.values():
        s.set_visible(False)
    b = f.add_subplot(grid[1])
    b.set_title("Pooled ratio and 95% interval", fontsize=10, color=ink, pad=10)
    b.axvline(1, color="#779598", lw=1.2)
    sel = [
        next(x for x in data if x["subset"] == "all" and x["method"] == k) for k in keys
    ]
    x0 = min(float(x["lo"]) for x in sel) - 0.035
    x1 = max(1.06, max(float(x["hi"]) for x in sel) + 0.035)
    pad = (x1 - x0) * 0.87
    for j, (r, s) in enumerate(zip(sel, labels)):
        u, x, v = [float(r[k]) for k in ["lo", "estimate", "hi"]]
        hue = teal if j >= 4 else ink
        b.plot([u, v], [j, j], lw=1.8, c=hue)
        b.scatter(x, j, s=32, c=hue, zorder=4)
        b.text(
            x0 - pad,
            j,
            s,
            color=hue,
            fontsize=9.4,
            va="center",
            weight="bold" if j == 4 else "regular",
        )
        b.text(
            x1 + (x1 - x0) * 0.19,
            j,
            f"{x:.2f}",
            color=hue,
            ha="right",
            fontsize=9,
            va="center",
        )
    b.set(ylim=(5.55, -0.55), xlim=(x0 - pad, x1 + (x1 - x0) * 0.20), yticks=[])
    step = .1 if x1 - x0 <= .6 else .2
    tick = np.arange(np.ceil(x0/step)*step,x1,step)
    b.set_xticks(tick, [f"{v:.2f}" for v in tick], fontsize=8.5, color=muted)
    b.tick_params(length=0)
    for s in b.spines.values():
        s.set_visible(False)
    f.text(
        0.04,
        0.095,
        "Rows show checkpoint and block. Green cells are below PCA, orange cells are above it.",
        fontsize=9.4,
        color=muted,
    )
    f.text(
        0.04,
        0.055,
        "Intervals resample 256 donor pairs together across all depths and checkpoints. They condition on the fitted axes.",
        fontsize=9.4,
        color=muted,
    )
    f.savefig("replication.png", dpi=170)
    plt.close(f)


if __name__ == "__main__":
    draw()
