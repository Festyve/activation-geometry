"""Compare measurements at different scales with labels for the actual estimands."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

from scale_analysis import rows

INK = "#142C3A"
TEAL = "#067669"
GRAY = "#50687A"
RUST = "#B44822"
GRID = "#DCE5E7"


def draw():
    series = rows("scale-binary-steps")
    fig = plt.figure(figsize=(12.4, 6.45), facecolor="white")
    fig.text(
        0.051,
        0.902,
        "When do six binary tests recover a four-piece error?",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.052,
        0.843,
        "Mistral-7B-v0.3     /     Four depths     /     12 prompts per panel     /     Three decompositions per prompt",
        fontsize=11.4,
        color=GRAY,
    )
    scale = np.arange(5)
    for k, (panel, title) in enumerate(
        [("semantic", "Semantic pairs"), ("natural", "Natural text")]
    ):
        ax = fig.add_axes([0.10 + k * 0.477, 0.215, 0.378, 0.435])
        ax.set_title(title, fontsize=13, color=INK, weight="bold", pad=12)
        ax.set_axisbelow(True)
        for side, col, label, c, fmt in [
            ("one", "original_pairs", "Original pairs", GRAY, "o--"),
            ("one", "spectral", "Rotated tests", TEAL, "o-"),
            ("both", "spectral", "Rotated tests at both signs", RUST, "s-"),
        ]:
            r = [
                v
                for v in series
                if v["suite"] == panel
                and v["method"] == v["block"] == "all"
                and v["setting"] == side
            ]
            r.sort(key=lambda v: float(v["step"]))
            assert len(r) == 5
            ax.plot(
                scale,
                [100 * float(v[col]) for v in r],
                fmt,
                color=c,
                label=label,
                lw=2.3,
                ms=6.4,
            )
        ax.set_yscale("log")
        ax.set_ylim(0.015, 27)
        ax.set_yticks(
            [0.02, 0.1, 0.5, 2, 10, 20], ["0.02%", "0.1%", "0.5%", "2%", "10%", "20%"]
        )
        ax.set_xticks(scale, ["1/16", "1/8", "1/4", "1/2", "Full edit"])
        ax.set_xlim(-0.16, 4.16)
        ax.grid(axis="y", color=GRID)
        ax.tick_params(which="both", length=0, labelcolor=GRAY, pad=8, labelsize=10.8)
        ax.spines[:].set_visible(False)
        if not k:
            ax.set_ylabel("Relative absolute error", color=INK, size=11.5, labelpad=6)
            fig.legend(
                *ax.get_legend_handles_labels(),
                ncols=3,
                frameon=False,
                loc="center",
                bbox_to_anchor=(0.5, 0.77),
                fontsize=11.6,
                labelcolor=INK,
            )
    fig.text(
        0.052,
        0.075,
        "Each curve divides summed absolute deviations by summed target losses. Lower is better. The vertical scale is logarithmic.",
        fontsize=10.5,
        color=GRAY,
    )
    fig.text(
        0.052,
        0.035,
        "Using both signs doubles the test budget and targets the mean of the two losses. Other curves use positive edits only.",
        fontsize=10.5,
        color=GRAY,
    )
    fig.savefig("binary-results.png", dpi=146)
    plt.close(fig)


if __name__ == "__main__":
    draw()
