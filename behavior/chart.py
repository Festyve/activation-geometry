"""Compact figure built from public summary statistics."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import read

INK = "#142B3F"
MUTED = "#486278"
GRID = "#DCE4E9"
TEAL = "#007F79"
BLUE = "#3051A5"
RUST = "#AC4524"
GREY = "#788C97"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)


def axes(fig, pos, n, title, desc, xlim, labels):
    ax = fig.add_axes(pos)
    ax.set_ylim(n - 0.47, -0.58)
    ax.set_xlim(*xlim)
    ax.set_yticks(np.arange(n), labels=labels)
    ax.tick_params(axis="both", length=0, pad=8, labelsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xticks(np.array([-1, -0.5, 0, 0.5, 1]))
    ax.set_xticklabels(["−1", "−.5", "0", ".5", "1"])
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.axvline(0, color="#A4B4BD", lw=1.2)
    for j in range(1, n):
        ax.axhline(j - 0.5, lw=0.7, color=GRID)
    x, y, _w, h = pos
    fig.text(x, y + h + 0.079, title, weight="bold", fontsize=13, ha="left")
    fig.text(x, y + h + 0.049, desc, fontsize=10, color=MUTED)
    return ax


def point(ax, y, stat, color, marker):
    lo, hi = stat["interval"]
    v = stat["estimate"]
    if v is None:
        return
    if lo is not None:
        ax.plot([lo, hi], [y, y], lw=2, color=color, alpha=0.68, solid_capstyle="round")
    ax.scatter(
        v, y, c=color, s=53, marker=marker, edgecolor="white", linewidth=0.7, zorder=4
    )


def legend(ax, entries):
    for k, (x, text, color, marker) in enumerate(entries):
        ax.scatter(
            x,
            1.061,
            transform=ax.transAxes,
            clip_on=False,
            c=color,
            s=35,
            marker=marker,
            zorder=7,
        )
        ax.text(
            x + 0.028,
            1.061,
            text,
            transform=ax.transAxes,
            color=color,
            fontsize=9.3,
            va="center",
        )


def main():
    summary = read("summary.json")["cells"]
    native = read("native-summary.json")
    order = ["qwen-squad", "qwen-bbq", "mistral-squad", "mistral-bbq"]
    names = ["Qwen · SQuAD", "Qwen · BBQ", "Mistral · SQuAD", "Mistral · BBQ"]
    models = ["qwen", "mistral"]
    fig = plt.figure(figsize=(13.8, 10.2), facecolor="white")
    fig.text(
        0.045,
        0.943,
        "Which steering effects transfer from letters to free answers?",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.045,
        0.903,
        "Qwen2.5-7B-Instruct  /  Mistral-7B-Instruct-v0.3     ·     16 paired edits     ·     36 held-out questions per dataset     ·     Spearman correlation",
        fontsize=11,
        color=MUTED,
    )
    a = axes(
        fig,
        [0.147, 0.535, 0.348, 0.234],
        4,
        "A    Which letters matter?",
        "Match just one part of the predictor to the test.",
        (-1.03, 1.03),
        names,
    )
    b = axes(
        fig,
        [0.612, 0.535, 0.348, 0.234],
        4,
        "B    Does the ranking transfer?",
        "Predict the same edits across four answer codes.",
        (-1.03, 1.03),
        names,
    )
    legend(
        a,
        [
            (0.01, "Scored letters only", TEAL, "o"),
            (0.445, "Prompt letters only", RUST, "D"),
        ],
    )
    legend(
        b,
        [
            (0.01, "Letter margin", BLUE, "o"),
            (0.36, "Free text", RUST, "D"),
            (0.65, "Free text ceiling", GREY, "|"),
        ],
    )
    for j, key in enumerate(order):
        stats = summary[key]["tests"]
        point(a, j - 0.135, stats["mc_output"], TEAL, "o")
        point(a, j + 0.135, stats["mc_input"], RUST, "D")
        point(b, j - 0.135, stats["mc_both"], BLUE, "o")
        point(b, j + 0.135, stats["free_single"], RUST, "D")
        name, ds = key.split("-")
        cap = read(name + "-ceilings.json")[ds]["all"]["ties_allowed"]
        b.plot([cap, cap], [j + 0.023, j + 0.26], color=GREY, lw=2.6, zorder=2)
    c = axes(
        fig,
        [0.147, 0.122, 0.348, 0.234],
        2,
        "C    Three-option BBQ",
        "Agreement after changing only the letter or the position.",
        (-1.03, 1.03),
        ["Qwen", "Mistral"],
    )
    d = axes(
        fig,
        [0.612, 0.122, 0.348, 0.234],
        4,
        "D    Predicting evidence caveats",
        "Compare two predictors that use no answer letters.",
        (-1.03, 1.03),
        names,
    )
    legend(
        c, [(0.01, "Letter changed", RUST, "D"), (0.46, "Position changed", TEAL, "o")]
    )
    legend(
        d, [(0.01, "Hidden contrast", TEAL, "o"), (0.53, "Vector cosine", BLUE, "D")]
    )
    for j, name in enumerate(models):
        extra = native[name]["margin"]
        point(c, j - 0.135, extra["change_letter"], RUST, "D")
        point(c, j + 0.135, extra["change_position"], TEAL, "o")
    for j, key in enumerate(order):
        stats = summary[key]["tests"]
        point(d, j - 0.135, stats["free_hidden"], TEAL, "o")
        point(d, j + 0.135, stats["free_cosine"], BLUE, "D")
    fig.text(
        0.045,
        0.055,
        "Bars show 95% paired bootstrap intervals conditional on defined ranks. Each draw resamples whole question blocks and edit axes.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.029,
        "Free text measures explicit signs of insufficient evidence. The ceiling in B applies only to the mean of four correlations.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig("answer-codes.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
