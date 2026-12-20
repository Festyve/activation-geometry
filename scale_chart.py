"""Standalone plot from scalar tables. No model or cached activations required."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path("results")
INK = "#142C3A"
TEAL = "#067669"
RUST = "#B34A22"
SLATE = "#50687A"
BORDER = "#CCDBDC"


def read(name):
    with (ROOT / ("scale-" + name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def one(rows, **kw):
    result = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    [row] = result
    return row


def interval(r, sim=False):
    keys = ["sim_low", "sim_high"] if sim else ["lo", "hi"]
    return float(r[keys[0]]), float(r[keys[1]])


def render(path="scale-results.png"):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.color": SLATE,
            "ytick.color": INK,
            "text.color": INK,
        }
    )
    ratios, truth = read("ratios"), read("effects")
    fig = plt.figure(figsize=(14.8, 7.35), facecolor="white")
    fig.text(
        0.042,
        0.91,
        "Can four activation edits predict their joint effect?",
        size=23,
        weight="bold",
    )
    fig.text(
        0.043,
        0.848,
        "Qwen2.5-7B and Mistral-7B-v0.3    /    Four depths per model    /    144 semantic pairs and 96 new articles",
        size=12.6,
        color=SLATE,
    )
    group = [
        ("factor", "Factorized"),
        ("matched", "Local matched"),
        ("motion", "Motion only"),
        ("paired", "Paired"),
        ("tail_raw", "Downstream fixed"),
        ("tail_matched", "Downstream matched"),
    ]
    tasks = [
        ("sentiment", "Sentiment"),
        ("biology", "Bird or fish"),
        ("geography", "Country or city"),
        ("binding", "Color binding"),
        ("spatial", "Left or right"),
        ("comparison", "Relative size"),
    ]
    bottom = 0.245
    height = 0.42
    axes = [
        fig.add_axes([0.169, bottom, 0.142, height]),
        fig.add_axes([0.408, bottom, 0.142, height]),
        fig.add_axes([0.762, bottom, 0.19, height]),
    ]
    estimates = []
    for i, suite in enumerate(["semantic", "natural"]):
        s = []
        for key, title in group:
            r = one(
                ratios, suite=suite, metric="kl", subset="all", method=key, ref="raw"
            )
            s.append(
                (
                    float(r["ratio"]),
                    *interval(r, i == 0 and key in ("matched", "factor")),
                )
            )
        estimates.append(s)
    a = np.array(estimates)
    lo = min(0.85, a[:, :, 1].min()) * 0.88
    hi = max(1.15, a[:, :, 2].max()) * 1.05
    fig.text(
        0.043,
        0.736,
        "Prediction error relative to ordinary curvature",
        weight="bold",
        size=13,
    )
    for i, values in enumerate(estimates):
        ax = axes[i]
        ax.set_xscale("log")
        ax.set_ylim(5.5, -0.5)
        ax.set_xlim(lo, hi)
        ax.axvline(1, color=INK, alpha=0.6, lw=1)
        if i == 0:
            ax.set_yticks(range(6), [x[1] for x in group], fontsize=11)
            ax.tick_params(axis="y", length=0, pad=9)
        else:
            ax.set_yticks([])
        for j, (v, l, h) in enumerate(values):
            c = TEAL if j < 2 else SLATE
            ax.plot([l, h], [j, j], c=c, lw=2)
            ax.scatter([v], [j], color=c, s=42, zorder=3)
            ax.text(
                1.08,
                j,
                f"{v:.3f}",
                ha="left",
                va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=10.5,
                color=c,
            )
        ticks = np.geomspace(lo, hi, 6)
        cand = np.array(
            [
                0.05,
                0.1,
                0.15,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
                1,
                1.2,
                1.4,
                1.6,
                1.8,
                2,
                2.5,
                3,
                4,
                5,
                7,
                10,
                15,
                20,
                30,
                50,
            ]
        )
        ticks = np.unique(cand[np.argmin(abs(np.log(ticks[:, None] / cand)), axis=1)])
        chosen = [1.0]
        for val in sorted(ticks, key=lambda x: abs(np.log(x))):
            if lo <= val <= hi and min(
                abs(np.log(val / np.array(chosen)))
            ) > 0.225 * np.log(hi / lo):
                chosen.append(val)
        ax.xaxis.set_major_locator(FixedLocator(sorted(chosen)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.minorticks_off()
        ax.tick_params(axis="x", length=0, pad=7, labelsize=10)
        ax.grid(axis="x", color=BORDER, zorder=-1, lw=0.65)
        ax.set_axisbelow(True)
        ax.set_title(
            ["Semantic pairs", "Natural text"][i],
            loc="center",
            size=11.5,
            pad=8,
            color=TEAL,
        )
    fig.add_artist(
        mpl.lines.Line2D(
            [0.625, 0.625],
            [0.204, 0.755],
            transform=fig.transFigure,
            color=BORDER,
            lw=1,
        )
    )
    ax = axes[-1]
    fig.text(0.656, 0.736, "Does the patch favor the donor?", weight="bold", size=13)
    ax.set_title("Log-odds change above random", size=11.2, pad=8, color=TEAL)
    ax.set_ylim(5.5, -0.5)
    ax.set_yticks(range(6), [t for _, t in tasks], fontsize=10.8)
    ax.axvline(0, color=INK, alpha=0.6, lw=1)
    for j, (task, _) in enumerate(tasks):
        r = one(truth, sample=task, group="all", metric="over_null")
        v = float(r["mean"])
        l, h = interval(r)
        c = TEAL if v >= 0 else RUST
        ax.plot([l, h], [j, j], lw=2, c=c)
        ax.scatter([v], [j], s=42, color=c, zorder=3)
    ax.grid(axis="x", color=BORDER, lw=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
    for a in axes:
        for j in range(5):
            a.axhline(j + 0.5, color="#E6EDED", lw=0.6)
    fig.text(
        0.043,
        0.120,
        "Left    Ratios below 1 favor the listed method. We pool the ratios on a log scale with equal weight per model and depth.",
        size=10.4,
        color=SLATE,
    )
    fig.text(
        0.043,
        0.078,
        "Right   The joint patch is shared across methods. Positive values favor the donor answer over a random patch of equal length.",
        size=10.4,
        color=SLATE,
    )
    fig.text(
        0.043,
        0.035,
        "Intervals resample pairs or article clusters. Nominal coverage is 97.5% for the first two semantic ratios and 95% elsewhere.",
        size=10.4,
        color=SLATE,
    )
    fig.savefig(path, dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    render()
