"""Overview figure from public CSV data."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .report import MODELS, OUT, read

ink = "#12283F"
muted = "#465D70"
teal = "#007769"
blue = "#4456AC"
rule = "#D9E2E6"
paper = "#FBFCFA"


def rows(key):
    return read(OUT / (key + ".csv"))


def val(tag, field, model, **kw):
    (r,) = [
        r
        for r in rows(tag)
        if r["model"] == model and all(r[k] == v for k, v in kw.items())
    ]
    return float(r[field])


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": ink,
        }
    )
    f = plt.figure(figsize=(14, 9), facecolor=paper)

    def label(x, y, s, size=12, color=ink, bold=False, ha="left"):
        f.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    def line(x, x2, y):
        f.add_artist(Line2D([x, x2], [y, y], color=rule, lw=1))

    label(0.04, 0.949, "Can two steering edits work together?", 25, bold=True)
    label(
        0.04,
        0.902,
        "24 held-out contrasts   /   276 pairs   /   8 binary choices per direction   /   post-block 18",
        12,
        muted,
    )
    for t, (model, col) in enumerate(zip(MODELS, [teal, blue])):
        label(
            0.775,
            0.965 - 0.037 * t,
            ("●  " if t == 0 else "◆  ") + model,
            12,
            col,
            True,
        )
    line(0.04, 0.96, 0.867)
    label(0.04, 0.829, "A   Failures found with a 25% review budget", 14, bold=True)
    label(0.04, 0.795, "New answer words, ranked by predicted harm", 11, muted)
    label(0.532, 0.829, "B   How much does vocabulary overlap help?", 14, bold=True)
    label(0.532, 0.795, "Margin rank correlation in the crossed follow-up", 11, muted)
    for ix in range(2):
        if ix == 0:
            keys = ["solo_drop", "clean_drop", "relative_norm", "cosine"]
            names = ["Endpoint gradient", "Clean gradient", "Length ratio", "Cosine"]
            tag = "prediction"
            key = "capture"
            left = 0.178
        else:
            keys = ["both", "readout", "input", "neither"]
            names = ["Both match", "Output only", "Input only", "Neither"]
            tag = "crossed"
            key = "rho"
            left = 0.639
        ax = f.add_axes(
            [left, 0.526, 0.306 if ix == 0 else 0.32, 0.235], facecolor=paper
        )
        ax.set_ylim(-0.5, 3.5)
        ax.set_yticks([3, 2, 1, 0], names)
        ax.tick_params(length=0, pad=9, labelsize=11)
        ax.spines[:].set_visible(False)
        if ix == 0:
            ax.set_xlim(0.09, 0.46)
            ax.set_xticks(
                [0.1, 0.2, 0.25, 0.3, 0.4], ["10%", "20%", "25%", "30%", "40%"]
            )
            ax.axvline(0.25, ls=(0, (3, 3)), lw=1.3, c="#8A7355")
        else:
            ax.set_xlim(0.1, 0.93)
            ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.grid(axis="x", color=rule, zorder=-1)
        for j, method in enumerate(keys):
            for pos, (model, c) in enumerate(zip(MODELS, [teal, blue])):
                filters = (
                    {"panel": "transfer", "method": method}
                    if ix == 0
                    else {"outcome": "average", "match": method}
                )
                mid, lo, hi = [
                    val(tag, key + suffix, model, **filters)
                    for suffix in ("", "_lo", "_hi")
                ]
                y = 3 - j + 0.11 - 0.22 * pos
                ax.plot([lo, hi], [y, y], lw=2, color=c, zorder=2)
                ax.plot(
                    mid,
                    y,
                    marker="o" if not pos else "D",
                    markersize=7 if not pos else 6,
                    c=c,
                    zorder=3,
                )
    label(
        0.04,
        0.454,
        "The dashed line marks random review. Intervals show the central 95% of 5,000 concept resamples.",
        11,
        muted,
    )
    line(0.04, 0.96, 0.425)
    label(
        0.04,
        0.385,
        "C   How often do both preferences win, and how many original wins are lost?",
        15,
        bold=True,
    )
    label(
        0.04,
        0.35,
        "Two separate questions per pair. New answer words. The KL columns measure drift on unrelated text in nats.",
        11,
        muted,
    )
    for t, (m, c) in enumerate(zip(MODELS, [teal, blue])):
        label(0.452 + t * 0.352, 0.301, m, 12, c, True, "center")
    label(0.044, 0.268, "Composition method", 11, muted, True)
    for base in [0.363, 0.715]:
        for off, s in zip([0, 0.112, 0.216], ["Both win ↑", "Lost ↓", "KL ↓"]):
            label(base + off, 0.268, s, 11, muted, True, "right")
    line(0.04, 0.96, 0.246)
    for j, (k, legend) in enumerate(
        [
            ("sum", "Addition"),
            ("solo", "Pair repair"),
            ("equal_angle", "Equal-angle control"),
            ("blend", "Independent blend"),
            ("gradient", "Gradient replacement"),
        ]
    ):
        y = 0.221 - 0.037 * j
        label(0.044, y, legend, 12, bold=(j == 1))
        for t, m in enumerate(MODELS):
            vals = [
                val("prevention", a, m, panel="transfer", method=k)
                for a in ("both", "additional_losses")
            ]
            kl = val("collateral", "mean_kl", m, panel="transfer", method=k)
            for x, s in zip(
                [0, 0.112, 0.216], [f"{vals[0]:.1%}", str(int(vals[1])), f"{kl:.3f}"]
            ):
                label(
                    0.363 + 0.352 * t + x,
                    y,
                    s,
                    12,
                    teal if t == 0 else blue,
                    True,
                    "right",
                )
    line(0.04, 0.96, 0.052)
    label(
        0.04,
        0.025,
        "Lost counts use the original 3,036 Qwen and 3,105 SmolLM standalone wins across partner assignments. Each model has 192 distinct questions.",
        10,
        muted,
    )
    f.savefig("interference.png", dpi=155, facecolor=paper)
    plt.close(f)


if __name__ == "__main__":
    main()
