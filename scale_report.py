"""Build a research report from the public CSVs, using embedded fonts and vector artwork."""

import csv
import os
import re
from pathlib import Path

import matplotlib
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

base = "https://github.com/Festyve/activation-geometry"
out = Path("results")


def read(name):
    with (out / (name + ".csv")).open() as fd:
        return list(csv.DictReader(fd))


def where(rows, **kw):
    return [r for r in rows if all(r[k] == str(v) for k, v in kw.items())]


def one(rows, **kw):
    [r] = where(rows, **kw)
    return r


def arr(rows, key):
    return np.array([float(r[key]) for r in rows])


def show(name):
    return "Qwen" if name.startswith("Qwen") else "Mistral"


def pct(x):
    return f"{100 * float(x):.1f}%"


def effect(x):
    return pct(abs(1 - float(x))) + (" lower" if float(x) < 1 else " higher")


def ratio(r):
    return f"{float(r['ratio']):.3f}"


def link(label, url):
    return f'<link color="#006B63" href="{url}">{label}</link>'


def local(label, file):
    return link(label, base + "/blob/main/" + file)


F = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for family, source in [
    ("Text", "STIXGeneral"),
    ("Strong", "STIXGeneralBol"),
    ("Em", "STIXGeneralItalic"),
    ("Sans", "DejaVuSans"),
    ("Bold", "DejaVuSans-Bold"),
    ("Mono", "DejaVuSansMono"),
]:
    pdfmetrics.registerFont(TTFont(family, str(F / (source + ".ttf"))))
pdfmetrics.registerFontFamily(
    "Text", normal="Text", bold="Strong", italic="Em", boldItalic="Strong"
)
pdfmetrics.registerFontFamily(
    "Sans", normal="Sans", bold="Bold", italic="Sans", boldItalic="Bold"
)
target = Path(os.environ.get("PAPER_PATH", "activation-geometry-7b.pdf"))
# Use the issue date for reproducible builds.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1797751076")
C = canvas.Canvas(str(target), pagesize=(612, 792), invariant=1, pageCompression=1)
C.setTitle("Predicting the effects of joint activation edits")
C.setAuthor("Festyve / Activation geometry research notes")
C.setCreator("Activation geometry study / scale_report.py")
C.setSubject("Two 7B language models, projection queries and fixed-total experiments")
ink = "#152A38"
teal = "#006D64"
gray = "#415C69"
light = "#B5C7C9"
ochre = "#A74729"
faint = "#EEF5F4"
X = 53
W = 506


def color(h):
    return HexColor(h)


def text(x, y, s, font="Text", size=12, c=ink, align=0):
    C.setFont(font, size)
    C.setFillColor(color(c))
    sw = pdfmetrics.stringWidth(str(s), font, size)
    x = x - align * sw
    assert x >= 12 and x + sw < 601, (page_no, x, sw, s)
    C.drawString(x, 792 - y, str(s))


def line(x, y, a, b, c=light, w=0.55):
    C.setStrokeColor(color(c))
    C.setLineWidth(w)
    C.line(x, 792 - y, a, 792 - b)


def dot(x, y, c, r=2.6):
    C.setFillColor(color(c))
    C.circle(x, 792 - y, r, fill=1, stroke=0)


def box(x, y, w, h, c=faint):
    C.setFillColor(color(c))
    C.rect(x, 792 - y - h, w, h, fill=1, stroke=0)


def begin(num, tag, title):
    global y, page_no
    page_no = num
    text(X, 36, "ACTIVATION GEOMETRY", "Bold", 8.3, teal)
    text(X + W, 36, tag.upper(), "Sans", 8.2, gray, 1)
    line(X, 47, X + W, 47)
    size = 23 if num != 1 else 26
    text(X, 85, title, "Strong", size)
    y = 100


def end():
    print("page", page_no, "end", round(y, 1), flush=True)
    if y > 740:
        raise ValueError("Page overflow")
    line(X, 749, X + W, 749)
    text(
        X,
        766,
        "Research report    /    December 2026    /    AI-assisted, unreviewed",
        "Sans",
        8.1,
        gray,
    )
    text(X + W, 766, str(page_no).zfill(2) + "    /    12", "Bold", 8.1, gray, 1)
    C.showPage()


def subscripts(s):
    s = (
        s.replace("ₓ", "<sub>x</sub>")
        .replace("⁴", '<super rise="4" size="9">4</super>')
        .replace("⁶", '<super rise="4" size="9">6</super>')
        .replace("ᵀ", '<super rise="4" size="9">T</super>')
        .replace("⁻¹", '<super rise="4" size="9">−1</super>')
    )
    return re.sub(
        "[₀₁₂₃₄₅₆₇₈₉ᵢⱼₖₙₘₜ]+",
        lambda m: (
            "<sub>"
            + m.group().translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉ᵢⱼₖₙₘₜ", "0123456789ijknmt"))
            + "</sub>"
        ),
        s,
    ).replace("<sub>", '<sub rise="2.6" size="9">')


def para(s, sz=12.1, leading=15.2, font="Text", c=ink, after=8, left=0):
    global y
    p = Paragraph(
        subscripts(s),
        ParagraphStyle(
            "Body",
            fontName=font,
            fontSize=sz,
            textColor=color(c),
            leading=leading,
            splitLongWords=0,
            spaceAfter=0,
            allowWidows=False,
        ),
    )
    _, h = p.wrap(W - left, 750)
    p.drawOn(C, X + left, 792 - y - h)
    y += h + after


def sub(s):
    global y
    y += 4
    text(X, y + 13, s, "Bold", 11.3, teal)
    y += 21


def cap(s):
    para(s, 9.1, 12.7, "Sans", gray, 10)


def eq(s, sz=14):
    global y
    box(X, y, W, 31)
    p = Paragraph(
        subscripts(s),
        ParagraphStyle(
            "Equation",
            fontName="Text",
            fontSize=sz,
            textColor=color(ink),
            leading=18,
            alignment=1,
        ),
    )
    _, h = p.wrap(W, 30)
    assert h <= 22, (h, s)
    p.drawOn(C, X, 792 - y - 7 - h)
    y += 40


def table(header, rows, widths, rowh=21, fs=9.1, accent=()):
    global y
    assert sum(widths) == W
    box(X, y, W, rowh, ink)
    for i, r in enumerate([header] + rows):
        if i in accent:
            box(X, y, W, rowh, "#E4F2EE")
        for j, s in enumerate(r):
            font = "Bold" if i == 0 or i in accent else "Sans"
            sz = fs - 0.3 if not i else fs
            width = pdfmetrics.stringWidth(str(s), font, sz)
            assert width < widths[j] - 6, (r, j, width, widths[j])
            text(
                X + sum(widths[:j]) + (6 if j == 0 else widths[j] - 6),
                y + rowh / 2 + sz * 0.36,
                s,
                font,
                sz,
                "#FFFFFF" if i == 0 else (teal if i in accent else ink),
                0 if j == 0 else 1,
            )
        y += rowh
        if i:
            line(X, y, X + W, y, "#D4E0E2", 0.45)
    y += 9


models = ["Qwen2.5-7B", "Mistral-7B-v0.3"]
ratios = read("scale-ratios")
eff = read("scale-effects")
cells = read("scale-cells")
orders = read("scale-orders")
sens = read("scale-sensitivity")
tasks = read("scale-tasks")
align = read("scale-alignment")
subgroups = read("scale-subgroups")
decisions = read("scale-decisions")
new_cells = read("scale-composition-cells")
new_eff = read("scale-composition-effects")
new_ratios = read("scale-composition-ratios")
new_sens = read("scale-composition-sensitivity")
optima = read("scale-optima")
overlap = read("scale-overlap")
binstep = read("scale-binary-steps")


def result(m, ref="raw", suite="semantic", metric="kl", subset="all"):
    return one(ratios, method=m, ref=ref, suite=suite, metric=metric, subset=subset)


def effectrow(key, part="all", group="all"):
    return one(eff, sample=part, group=group, metric=key)


def r(m, *args, **kw):
    return ratio(result(m, *args, **kw))


def bounds(row, adjust=False, d=3):
    a, b = ("sim_low", "sim_high") if adjust else ("lo", "hi")
    return f"{float(row[a]):.{d}f}–{float(row[b]):.{d}f}"


def outc(key, part="all", group="all"):
    return float(effectrow(key, part, group)["mean"])


def rat(key, suite="semantic", part="all"):
    return one(tasks, method=key, suite=suite, sample=part)


def heading(note):
    para(note, 10.7, 14.2, "Sans", teal, 13)


def twopanel(methods, height=19, size=9.2, accent=()):
    data = []
    for m, k in methods:
        a = result(m)
        b = result(m, suite="natural")
        data.append([k, ratio(a), bounds(a), ratio(b), bounds(b)])
    table(
        ["Estimator", "Semantic", "95% interval", "Text", "95% interval"],
        data,
        [176, 66, 99, 60, 105],
        height,
        size,
        accent,
    )


def divider(links):
    cap("   /   ".join([local(a, k) for a, k in links]))


F1 = result("factor")
M1 = result("matched")
T1 = result("tail_matched")
T2 = result("tail_matched", suite="natural")


def first():
    global y
    begin(
        1,
        "Research report   /   two model families",
        "Predicting the effects of joint activation edits",
    )
    heading("When does a coordinate system make separate changes add up?")
    para(
        "<b>Abstract.</b> A model’s response to a joint edit may be predictable from its response to each component. A split with nearly all the change on one axis can make this test easy. We compare methods on Qwen2.5-7B and Mistral-7B-v0.3. We test whether weighting curvature by observed edits helps, then hold every component length and inner product fixed to isolate orientation."
    )
    para(
        f"On six controlled semantic tasks, the fixed factorized fit gave a KL ratio of <b>{ratio(F1)}</b> against ordinary curvature (97.5% interval {bounds(F1, True)}). The matched-length fit using local curvature gave <b>{ratio(M1)}</b> ({bounds(M1, True)}). A control fitting only the distribution of displacements gave {r('motion')}. Ratios below one favor the candidate. The factorized basis passed the planned threshold, and the local matched rule missed it."
    )
    sub("Separate the effect from the prediction")
    para(
        "For example, swap which object is red and which is blue. A projected activation patch can change the model’s preference between those words. We then test how well the four singleton responses predict the effect of that one patch. The joint edit is identical across decompositions."
    )
    # A diagram of two complementary orthogonal splits with identical lengths.
    box(X, y, W, 92)
    for j in [0, 1]:
        xx = X + 18 + j * 144
        a0 = y + 45
        sign = 1 if j == 0 else -1
        dx = 86
        xx1 = xx + dx * 0.8
        yy = a0 - sign * dx * 0.4
        line(xx, a0, xx + dx, a0, gray, 1)
        line(xx, a0, xx1, yy, teal, 2.1)
        line(xx1, yy, xx + dx, a0, ochre, 2.1)
        dot(xx, a0, ink, 2.3)
        dot(xx + dx, a0, ink, 2.3)
        dot(xx1, yy, teal, 2.3)
    text(X + 292, y + 24, "A two-piece illustration", "Bold", 9.7, ink)
    text(X + 292, y + 43, "Both paths end at the same edit.", "Sans", 9.2, ink)
    text(X + 292, y + 58, "Each colored segment keeps its", "Sans", 9.2, ink)
    text(X + 292, y + 73, "length. Its orientation can change.", "Sans", 9.2, ink)
    y += 103
    sub("What the downstream control adds")
    para(
        f"An exploratory fit using finite differences through all remaining layers held lengths fixed and gave ratios of <b>{ratio(T1)}</b> on semantic pairs and <b>{ratio(T2)}</b> on held-out WikiText windows. It won at seven of eight sites in each panel. The rotation depends on the edit. Even the ordinary baseline already predicted the preferred semantic answer on 2,303 of 2,304 observations. These are refinements in predicting the edited distribution, with no gain in task accuracy established."
    )
    transfer_ratio = one(new_ratios, metric="kl", method="tail_matched", ref="raw")
    para(
        f"In a follow-up with 48 new Mistral records, each edit combined changes for two different questions. With the original fits frozen, downstream matching beat ordinary curvature at all four depths. The pooled ratio was <b>{ratio(transfer_ratio)}</b> (descriptive 95% interval {bounds(transfer_ratio)})."
    )
    para(
        "We derive the orders of interaction visible to different rotation controls. We give sharp recovery bounds for two observation models. With only scalar errors, six binary tests and three total directions are necessary and sufficient for a generic four-piece interaction at second order. Finite edits can violate the approximations that motivate these methods."
    )
    divider(
        [
            ("Plans", "docs/scale-plan.md"),
            ("Numerical evidence", "results/scale-ratios.csv"),
            ("Proofs", "docs/fixed-total.md"),
            ("Reproduce", "docs/scale-reproduce.md"),
        ]
    )
    end()


def setup():
    begin(
        2,
        "Design   /   intervention and readout",
        "Two tests of a shared prediction rule",
    )
    para(
        "Use public unquantized base checkpoints. At the last token of a source prompt, project the activation difference from a donor into four fitted directions. Hold this total z fixed across methods. A rotation U of the subspace gives four components dᵢ = uᵢ (uᵢᵀ z)."
    )
    eq(
        "A(D) = F(0) + ∑ᵢ [ F(dᵢ) − F(0) ] &nbsp;&nbsp;&nbsp; with &nbsp;&nbsp;&nbsp; ∑ᵢ dᵢ = z"
    )
    para(
        "F is the model’s final residual before the last normalization. Pass both A and the true F(z) through the final RMSNorm, unembedding and softmax. The primary loss is KL(true joint || predicted joint) over every vocabulary token, in nats. A duplicate unchanged path checks numerical noise."
    )
    table(
        ["Panel", "Fitting prompts", "Test prompts", "Unit resampled"],
        [
            ["Semantic", "96", "288", "144 pairs"],
            ["WikiText", "96", "192", "48 article pairs"],
        ],
        [134, 125, 111, 136],
        20,
    )
    cap(
        "Qwen2.5-7B uses blocks 7, 14, 21 and 28. Mistral-7B-v0.3 uses 8, 16, 24 and 32. Sites are numbered from one. The same text cases are used across models and sites."
    )
    sub("How the two panels differ")
    para(
        "<b>Semantic pairs.</b> Six tasks contribute eight training and 24 different test pairs each. Pairs change a label or relation and share a question format. Each prompt is used in both donor and recipient roles. Use the top right singular vectors of unit training contrasts. Edit the residual after attention and recompute the normalized MLP input. The change also enters the skip connection."
    )
    para(
        "<b>Natural text.</b> Use centered PCA of training activations. Edit only the normalized MLP input and keep the residual path fixed. Sample two 32-token windows per article from 96 WikiText articles outside the earlier 512. Pair the articles and use each window in both directions. Changes in both the input distribution and intervention site preclude attributing panel differences to text alone."
    )
    sub("The two planned comparisons")
    para(
        "Ordinary curvature minimizes squared off-diagonal local Hessian entries, summed across outputs and scaled by squared block output norm. The factorized fit weights mixed effects by observed training displacements. The matched fit rotates the ordinary split separately for each z while preserving the component Gram. Both use only training curvature to fit their metric. Neither observes a test joint response before making its prediction."
    )
    para(
        "We recorded the two semantic comparisons before either 7B run. A 0.5B checkpoint was used for development and excluded. At each 7B checkpoint the implementation matched the reference top token on all 16 validation sequences, including eight edited sequences. The maximum relative discrepancy in normalized states was below 0.001%.",
    )
    divider(
        [
            ("Prompt pairs", "results/scale-prompts.json"),
            ("Article indices", "results/scale-articles.json"),
            ("Code and input files", "docs/scale-reproduce.md"),
        ]
    )
    end()


def main_table():
    begin(
        3,
        "Primary results   /   semantic pairs",
        "Two planned tests against ordinary curvature",
    )
    para(
        "Ratios below one mean lower KL for the candidate method. Each row compares responses to the same joint patches at one site. Each pooled value is a geometric mean of ratios of site means. Only the two pooled semantic estimates are confirmatory within the project plan."
    )
    data = []
    for name in models:
        sites = [7, 14, 21, 28] if name == models[0] else [8, 16, 24, 32]
        for block in sites:

            def cell(k):
                return one(
                    cells,
                    suite="semantic",
                    model=name,
                    block=block,
                    metric="kl",
                    method=k,
                )

            data.append(
                [
                    show(name) + "  ·  " + str(block),
                    f"{float(cell('raw')['mean']):.2e}",
                    f"{float(cell('factor')['ratio']):.3f}",
                    f"{float(cell('matched')['ratio']):.3f}",
                    f"{float(cell('tail_matched')['ratio']):.3f}",
                ]
            )
    data.append(["All sites", "", ratio(F1), ratio(M1), ratio(T1)])
    table(
        ["Model and block", "Raw KL", "Factorized", "Matched", "Downstream*"],
        data,
        [125, 95, 88, 88, 110],
        19.1,
        9.4,
        (9,),
    )
    cap(
        "Raw KL is the mean loss of the ordinary curvature frame in nats. All other columns are ratios to that baseline. *Downstream denotes the exploratory, length-matched fit on page 5."
    )
    sub("Paired uncertainty")
    for title, row in [("Factorized", F1), ("Matched", M1)]:
        test = "meets" if float(row["sim_high"]) < 1 else "does not meet"
        para(
            f"<b>{title}.</b> Ratio {ratio(row)}, 97.5% interval {bounds(row, True)}. The method wins at {row['sites']} of eight sites and on {pct(row['individual'])} of individual comparisons. It {test} the planned requirement that the upper endpoint be below one."
        )
    para(
        "We resampled reciprocal pairs within each task 10,000 times with the same draws for all depths, checkpoints and methods. Two 97.5% intervals target 95% family coverage by Bonferroni. Intervals are approximate and conditional on the trained axes, templates and checkpoints. They do not sample new model families."
    )
    a = one(sens, suite="semantic", method="factor", baseline="raw")
    para(
        f"Removing any single reciprocal pair gave pooled factorized ratios between {float(a['drop_one_min']):.3f} and {float(a['drop_one_max']):.3f}. Removing the largest 1% of case errors within sites gave {float(a['trim01']):.3f}. Both sensitivity checks use the same exclusions for the two methods."
    )
    para(
        f"Among 1,656 cases where the model preferred the correct answer in both directions, the downstream matched ratio was {ratio(one(subgroups, suite='semantic', subgroup='both_correct', metric='kl', method='tail_matched', ref='raw'))}. This subgroup was added after the Qwen results. On the full sample the matched downstream ratio was {ratio(T1)} (95% interval {bounds(T1)}).",
    )
    divider(
        [
            ("Per-site estimates", "results/scale-cells.csv"),
            ("Uncertainty", "results/scale-ratios.csv"),
            ("Sensitivity", "results/scale-sensitivity.csv"),
        ]
    )
    end()


def semantic():
    begin(
        4,
        "Interpretation   /   behavioral measurements",
        "Does the joint patch move the answer?",
    )
    para(
        "Each task supplies a pair of single-token candidate answers. Measure the donor logit minus the source logit. The change in this margin is a change in log odds. Compare the patch with an independent random direction of identical norm inside the fitted subspace. Both start at the same source prompt."
    )
    keys = [
        ("sentiment", "Sentiment"),
        ("biology", "Bird or fish"),
        ("geography", "Country or city"),
        ("binding", "Color binding"),
        ("spatial", "Left or right"),
        ("comparison", "Relative size"),
        ("all", "All tasks"),
    ]
    rows = []
    for k, label in keys:
        ef = effectrow("over_null", k)
        rows.append(
            [
                label,
                pct(outc("source_preferred", k)),
                f"{outc('gain', k):+.3f}",
                f"{outc('null_gain', k):+.3f}",
                f"{outc('over_null', k):+.3f}",
                bounds(ef, False, 3),
            ]
        )
    table(
        ["Task", "Clean", "Gain", "Random", "Net", "Net 95% interval"],
        rows,
        [126, 65, 62, 73, 55, 125],
        20,
        9.3,
        (7,),
    )
    cap(
        "Clean is the fraction preferring the labeled source over the donor answer before patching. Gain and Random are mean changes in log odds. Net subtracts the random change. The same joint patch is evaluated across all decomposition methods."
    )
    sub("How often does the preference switch?")
    para(
        f"On {pct(outc('toward_donor'))} of site-prompt observations the intended patch increased donor preference. Among observations initially preferring the source, {pct(outc('switch'))} switched to the donor, compared with {pct(outc('null_switch'))} under the random patch. These are comparisons between two answer words. They do not imply the answer was the most probable token in the vocabulary."
    )
    para(
        f"The median semantic projection retained {pct(rat('raw')['share'])} of squared donor displacement. At baseline the two directions of a pair were both answered correctly for {pct(outc('clean_pair_both'))} of pair-site observations. We kept every case in the main analysis."
    )
    para(
        "Four tasks drive the mean effect. On left versus right and relative size, the differences from the random control are both close to zero. The four-dimensional projection carries little usable evidence for these two contrasts under this test. We cannot infer that the whole model lacks this information."
    )
    sub("Accuracy of the predicted effect")
    a = result("factor", metric="margin_mse")
    b = result("tail_matched", metric="margin_mse")
    para(
        f"Using the squared error of the predicted answer margin, the factorized-to-ordinary ratio was {ratio(a)} ({bounds(a)}). For the downstream length-matched rule it was {ratio(b)} ({bounds(b)}). These descriptive intervals address prediction. A better prediction cannot change the common patch’s actual effect."
    )
    divider(
        [
            ("Effect estimates", "results/scale-effects.csv"),
            ("Task breakdown", "results/scale-tasks.csv"),
            ("Clean-answer checks", "results/scale-subgroups.csv"),
        ]
    )
    end()


def controls():
    begin(5, "Mechanism   /   secondary contrasts", "Do the gains require curvature?")
    para(
        "Motion alone fits a basis concentrating the training displacement onto fewer components. The paired fit uses the Hessian and displacement from the same case. Factorized uses every training Hessian with every training displacement. The local matched method starts with the ordinary components, then rotates them while preserving all their inner products."
    )
    twopanel(
        [
            ("pca", "Contrast axes or PCA"),
            ("motion", "Motion alone"),
            ("paired", "Paired"),
            ("factor", "Factorized"),
            ("matched", "Local matched"),
            ("random", "Random matched"),
            ("context", "Test-input curvature*"),
            ("tail_raw", "Downstream ordinary"),
            ("tail_factor", "Downstream factorized"),
            ("tail_matched", "Downstream matched"),
            ("tail_own", "Matched to downstream"),
        ],
        18.5,
        9.1,
        (4, 10),
    )
    cap(
        "Every column compares against the original ordinary local frame. *Test-input curvature uses held-out local derivatives. The last row preserves the lengths of the downstream ordinary frame. Text and semantic interventions target different inputs. All intervals on this page are descriptive."
    )
    sub("A displacement-only explanation")
    comp = result("factor", "motion")
    al = where(align, suite="semantic", method="factor", ref="motion")
    a = arr(al, "matched_squared_cosine")
    para(
        f"On semantic cases the ratio of factorized to motion-only KL was {ratio(comp)} ({bounds(comp)}). Matching axes to maximize squared cosine gave an average of {a.mean():.4f} across sites, ranging from {a.min():.4f} to {a.max():.4f}. Close alignment weakens the case for crediting that improvement specifically to curvature."
    )
    sub("A stronger test at fixed lengths")
    para(
        "Estimate curvature of the final residual with 20 central-difference probes per training case and site. Weight its outputs by the local KL metric of the clean readout, normalize each Gram to unit trace and average. Use this metric to select a length-preserving rotation of the original split. Every test case still uses four singleton model calls."
    )
    para(
        f"On semantic cases the ratio to the local matched rule was {r('tail_matched', 'matched')}. The corresponding natural-text ratio was {r('tail_matched', 'matched', 'natural')}. The text interval {bounds(result('tail_matched', 'matched', 'natural'))} includes one. On that panel we cannot establish a benefit over the cheaper local fit."
    )
    end()


def rotations():
    begin(
        7,
        "Geometry   /   rotation controls",
        "Different rotations reveal different orders",
    )
    para(
        "Let D contain component edits as columns and z their sum. For a smooth response F at the clean input, write H for its Hessian. At a small scale t, compare the true change with the sum of the component changes. The constant and linear terms cancel."
    )
    eq("F(tz) − A(tD) = (t² / 2) H[zzᵀ − DDᵀ] + O(t³)")
    para(
        "<b>Rotate columns.</b> Replacing D by DQ, where Q is orthogonal and fixes the all-ones vector, keeps both the sum and DDᵀ fixed. A change in the summed prediction starts at cubic order. Reflecting each set of columns about its centroid and averaging removes the varying cubic term as well. This argument concerns the singleton sum. It does not imply invariance of coalition fits [1]."
    )
    para(
        "<b>Rotate the input.</b> Replacing D by RD with R orthogonal and Rz = z preserves DᵀD. Every component length and pairwise angle stays fixed. The summed prediction can change at second order. For an orthogonal split the quadratic tensor has squared Frobenius norm ‖z‖⁴ − ∑ᵢ ‖dᵢ‖⁴. Concentration alone can make this small."
    )
    sub("A local test on the actual blocks")
    rows = []
    for model in models:
        for suite in ["semantic", "natural"]:

            def value(k):
                row = one(
                    orders,
                    model=model,
                    suite=suite,
                    kind=k,
                    block="all",
                    step="0.015625",
                )
                return f"{float(row['exponent']):.3f}"

            rows.append(
                [
                    show(model),
                    suite.capitalize(),
                    value("length"),
                    value("columns"),
                    value("even"),
                ]
            )
    table(
        ["Model", "Panel", "Lengths", "Columns", "Symmetrized"],
        rows,
        [103, 112, 82, 83, 126],
        20,
        9.3,
    )
    cap(
        "Expected powers are 2, 3 and 4 if the leading coefficient survives. Observed values are log₂ ratios of root mean square contrasts at 1/32 and 1/64 scale, with 12 examples at each of four depths. Measurements use local responses computed in double precision."
    )
    sub("What is hidden at second order?")
    para(
        "Under uniform column rotation the centered columns are a linear image of a rotating regular simplex. Its third moment is trace-free. The variance of the singleton sum divided by t⁶ tends to the squared Frobenius norm of the pulled-back trace-free third derivative divided by 6k(k + 3), for k columns. The proof uses classical spherical harmonics [4]. Finite-scale output comparisons can be far from that limit."
    )
    para(
        "At full step the random column rotation had a semantic KL ratio of 50.76 against the ordinary prediction. Cancellation of quadratic terms in a difference of predictions does not imply that the remaining terms are small compared with the ordinary method’s error."
    )
    divider(
        [
            ("Rotation proof and mean loss", "docs/rotation-theory.md"),
            ("Scaling observations", "results/scale-orders.csv"),
        ]
    )
    end()


def theorem():
    begin(
        8,
        "Theory   /   fixed-total design",
        "One calibration edit can identify mixed effects",
    )
    para(
        "Suppose every experiment must decompose the same unit vector e into orthogonal pieces. Observing one joint-minus-summed contrast measures the Hessian against M = eeᵀ − DDᵀ at second order. Since tr M = 0, the isotropic part cannot be observed. The traceless part suffices to evaluate this interaction for any orthogonal split, even with a new total."
    )
    sub("Sharp worst-direction information")
    para(
        "<b>Theorem.</b> For dimension d ≥ 3 and any distribution over such splits, form the second moment of M on traceless symmetric matrices in Frobenius coordinates. The largest possible minimum eigenvalue per observation, and the squared-length shares attaining it, are"
    )
    eq(
        "λ* = (d + 1) / [2(d − 1)(d + 2)²] &nbsp;&nbsp;&nbsp;&nbsp; a± = (1 ± 1/√(d + 2)) / 2",
        13.4,
    )
    para(
        "Every optimum has exactly two nonzero pieces with these shares. Orienting them uniformly about e attains the bound. This is E-optimal experimental design [5]. Equal weighting per contrast is part of the statement. Correlated probe errors and finite-step bias are outside the guarantee."
    )
    sub("Why a binary split is necessary")
    para(
        "Put p = d − 1 and δ = eᵀ M e. Orthogonality gives δ = ‖M‖². Decompose the traceless space into the axisymmetric line about e, the cross block and traceless forms on its perpendicular space. Their dimensions are 1, p and h = p(p + 1)/2 − 1. The squared projection onto the line is dδ²/p. On the third block it is at most (1 − 1/p)δ² since the compressed second moment is positive with trace δ."
    )
    para(
        "Take s² to be the mean of δ². Average Rayleigh quotients over the last block and over the last two blocks together give the two upper bounds below. The latter uses E[δ] ≤ s."
    )
    eq("λₘᵢₙ ≤ min { 2s² / [p(p + 2)],   (s − ds²/p) / (p + h) }")
    para(
        "The smaller bound peaks at their positive crossing. Equality requires constant δ and rank one for the compressed second moment. Removing the total direction lowers rank by one, so exactly two orthogonal pieces remain in the original split. The full proof constructs the attaining design and shows that its condition number is optimal too."
    )
    para(
        "In four dimensions the shares are about 70.4% and 29.6%. Twelve icosahedron orientations give eight information eigenvalues of 5/216 and one of 50/216. Equal binary shares would hide all three cross directions."
    )
    divider(
        [
            ("Derivation and equality cases", "docs/fixed-total.md"),
            ("Numerical checks, 3D to 12D", "test_design.py"),
        ]
    )
    end()


def extra():
    begin(
        10,
        "Extensions   /   changing the query budget",
        "What changes with different model calls?",
    )
    para(
        "The previous comparisons add four singleton effects. We now change the information available or the prediction rule. These experiments address distinct questions. If the only aim were to obtain the full joint output, one forward pass would suffice."
    )
    sub("Calibrating on a perpendicular edit")
    para(
        "At each input draw a direction perpendicular to the intended edit and use half its length. Evaluate that one calibration total and 12 binary decompositions from page 8. Use 25 extra calls to estimate the missing interaction for the ordinary or factorized frame, with no fitted shrinkage. A standard central-difference control uses 20 extra calls along multiple totals."
    )
    sub("Four projection probes")
    para(
        "Any projection u onto a line satisfies uᵀ(z − u) = 0. For squared-length share a, average responses to two probes a z ± √(a(1 − a)) ‖z‖ v with unit v perpendicular to z. Call this S(a). For a quadratic response it is quadratic in a because odd transverse terms cancel."
    )
    eq("F(z) ≈ F(0) − 3 S(1/3) + 3 S(2/3)")
    para(
        "These four probes form two different binary splits. The signed formula is exact on quadratic maps. It spends twice the total squared input length of one four-piece orthogonal split. Matching that budget requires smaller probes, increasing worst-case noise amplification from 7 to 49. Target-ray controls remove the projection constraint."
    )
    twopanel(
        [
            ("binary_raw", "Fixed total + ordinary"),
            ("central_raw", "Central + ordinary"),
            ("binary_factor", "Fixed total + factorized"),
            ("central_factor", "Central + factorized"),
            ("arc", "Signed projection"),
            ("average", "Same probes, additive"),
            ("equal_energy", "Energy matched"),
            ("ray", "Ray, two fractions"),
            ("distance", "Ray, two distances"),
            ("ray4", "Ray, four fractions"),
        ],
        17.8,
        8.9,
    )
    cap(
        "Ratios are relative to ordinary curvature. The standard central control used fewer calls and had lower pooled KL than the fixed-total calibration. Signed projection beat addition on identical probes but performed poorly on semantic cases. The four calls along the target ray worked especially well on text."
    )
    divider(
        [
            ("Projection argument", "docs/projections.md"),
            ("Calibration plan", "docs/recovery-plan.md"),
            ("Query plan", "docs/projection-plan.md"),
        ]
    )
    end()


def training():
    begin(
        6,
        "Training   /   optimization checks",
        "Could the optimizer explain the gains?",
    )
    para(
        "A weak optimizer could make ordinary curvature look worse. A large family of minimizers could make the agreement on page 5 accidental. We audited the six optimized fixed frames at each site after fitting them. These checks use the same training data and never change a held-out prediction."
    )
    sub("The ambiguity in the score")
    para(
        "Let Q remove the diagonal in a candidate frame, acting on traceless symmetric matrices. K is the mean Gram of the local Hessian. R is the second moment of the traceless part of zzᵀ. The factorized loss has an exact exchange symmetry."
    )
    eq("4 L(Q) = tr(K Q R Q) = tr(R Q K Q)")
    para(
        "An isotropic R recovers ordinary curvature. An isotropic K recovers motion-only fitting. If both are hidden, even observing this loss for every frame need not distinguish them. To see this, choose the two fourth moments from uniform directions and a mixture with a point mass. Either can be a Hessian Gram. Exchanging them leaves every score unchanged. We measure the two inputs separately."
    )
    sub("What near-optimal frames can look like")
    para(
        "In four dimensions, a change of the diagonal projector is a symmetric trace-free tensor of order four. In its 25 coordinates t we add the quadratic projector constraints to the normalized excess loss. On feasible frames the result equals tᵀJt + 2hᵀt. When J is positive definite, completing the square bounds the objective gap and the distance from the fitted projector to every minimizer. We combine two such distances by the triangle inequality and bound axis overlap."
    )
    rows = []
    for m in models:
        for s in ["semantic", "natural"]:
            group = where(optima, model=m, suite=s)
            raw = arr(where(group, method="raw"), "rel_gap")
            joint = where(overlap, model=m, suite=s, method="factor", ref="motion")
            rows.append(
                [
                    show(m),
                    s.capitalize(),
                    f"{raw.max():.2e}",
                    f"{arr(group, 'rel_gap').max():.2e}",
                    f"{arr(joint, 'lower').min():.4f}",
                    f"{arr(joint, 'lower_001').min():.4f}",
                ]
            )
    table(
        ["Model", "Panel", "Raw gap", "Max gap", "Overlap", "At 0.1%"],
        rows,
        [88, 92, 81, 81, 81, 83],
        20,
        9.1,
    )
    cap(
        "Gaps are upper bounds on relative training suboptimality, maximized over depths for the ordinary frame or all six fits. Overlap is the lowest bound over depths on the mean squared cosine after matching axes of any factorized and motion-only optimizers. The last column allows losses up to 0.1% above the fitted value."
    )
    para(
        "These are floating-point bounds without interval arithmetic. They describe training optimization in the measured 4D subspace. They do not bound future KL, changing the training sample, or the optimum of a rotation chosen separately for each edit."
    )
    divider(
        [
            ("Training bounds", "docs/training-bounds.md"),
            ("Dual checks", "results/scale-optima.csv"),
            ("Overlap", "results/scale-overlap.csv"),
            ("Exchange symmetry", "docs/binary.md"),
        ]
    )
    end()


def binary_page():
    begin(9, "Theory   /   squared errors", "What can two-piece tests tell us?")
    para(
        "Suppose each test returns only the leading squared error q(B) for a binary orthogonal split of a unit total. Here q is an unknown positive semidefinite quadratic form on traceless matrices. The fixed-total construction on page 8 observes a vector. Losing that vector changes what is identifiable."
    )
    sub("A sharp result for a specified target")
    para(
        "For a symmetric traceless target M of rank r ≥ 2 with nonzero eigenpairs (λᵢ, vᵢ), the exact worst-case cost is r(r − 1)/2 scalar tests and r − 1 distinct total directions, allowing deterministic adaptivity. For i&lt;j split vᵢ into (vᵢ ± vⱼ)/2, yielding Bᵢⱼ = (vᵢvᵢᵀ − vⱼvⱼᵀ)/2. The eigenvalues sum to zero, so polarization gives"
    )
    eq(
        "q(M) = −4 ∑<sub>i&lt;j</sub> λᵢ λⱼ q(Bᵢⱼ) &nbsp;&nbsp; with noise factor &nbsp;&nbsp; Γ = 4 ∑<sub>i&lt;j</sub> |λᵢ λⱼ|",
        13,
    )
    para(
        "For necessity, evaluate the algorithm on a positive definite form. The target functional must lie in the span of the observed ones, or an invisible perturbation changes the answer. Apply this relation to the matrix of two-by-two minors. Its rank is r(r − 1)/2 for M and at most one per binary test. Each binary range is spanned in exterior coordinates by a total wedged with a piece. Projecting away all totals must leave at most one dimension of the range of M."
    )
    para(
        "For bounded scalar noise the sum of absolute weights is optimal. Four times the nuclear norm of the matrix of minors equals Γ. Its dual sign witness is bounded by one on every binary test. Perturbing a sufficiently positive form by either sign of this witness proves the lower bound. Γ is at most three for a unit-total four-piece split."
    )
    sub("Finite edits in Mistral")
    panels = []
    for s in ["semantic", "natural"]:
        for side in ["one", "both"]:

            def val(t):
                return one(
                    binstep, suite=s, setting=side, block="all", method="all", step=t
                )

            a, b = val("1"), val("0.0625")
            panels.append(
                [
                    s.capitalize(),
                    "Positive" if side == "one" else "Both",
                    pct(a["spectral"]),
                    pct(a["original_pairs"]),
                    f"{100 * float(b['spectral']):.3f}%",
                    f"{float(b['spectral_power']):.2f}",
                ]
            )
    table(
        ["Panel", "Sign", "Full step", "Pair sum", "At 1/16", "Power"],
        panels,
        [97, 81, 83, 86, 84, 75],
        19,
        9.1,
    )
    cap(
        "Each entry uses 12 prompts, four depths and three splits per panel. Errors divide summed absolute deviations by summed target losses. Pair sum simply adds the unrotated pair errors at full step. Both averages positive and negative losses, doubling cost and changing the target. Power compares the last two scales. These are local tests, separate from prediction of final outputs."
    )
    para(
        f"The {local('full curves', 'binary-results.png')} show the trade-off. Rotated tests converged as the edit shrank. At full strength the unrotated pair sum did better on semantic prompts. No reconstructed score was negative in this diagnostic."
    )
    divider(
        [
            ("Proof", "docs/binary.md"),
            ("Finite measurements", "results/scale-binary-steps.csv"),
            ("Derivative checks", "results/scale-binary-check.csv"),
        ]
    )
    end()


def transfer():
    begin(11, "Transfer   /   two questions", "When two facts change at once")

    def cell0(k):
        return one(decisions, suite="semantic", method=k, group="all")

    a, b = cell0("raw"), cell0("tail_matched")
    para(
        f"On the initial {int(a['n']):,} semantic site-prompt observations, ordinary curvature missed the model’s two-answer preference once. Downstream matching made no such errors. The corresponding counts for disagreement with the edited model’s top token were {a['top_errors']} and {b['top_errors']}. These counts explain why a lower KL can have limited practical impact."
    )
    sub("A fresh test on Mistral")
    para(
        "After seeing both semantic panels, we selected the four tasks with appreciable effects and wrote 48 new records. Each has two fields and two versions. For example, a review changes from faultless to horrid while the listed animal changes from a heron to a barramundi. One question asks for sentiment and the other asks for animal class. Each question gives one projected change between versions. Add the two changes and apply this same total to each question ending. Reverse the patch for the other version."
    )
    para(
        "We froze all four Mistral sites and training fits. A baseline with access to the two original changes predicts their sum from two singleton calls. Other rules use four calls and the combined change. We recorded a directional prediction for downstream matching versus ordinary curvature before this new test."
    )
    entries = []
    for k, label in [
        ("raw", "Ordinary"),
        ("motion", "Motion only"),
        ("factor", "Factorized"),
        ("matched", "Local matched"),
        ("tail_raw", "Downstream fixed"),
        ("tail_matched", "Downstream matched"),
        ("two", "Original two changes"),
    ]:
        c = one(new_cells, block="all", method=k)
        q = one(new_ratios, metric="kl", method=k, ref="raw") if k != "raw" else None
        entries.append(
            [
                label,
                f"{float(c['kl']):.2e}",
                ratio(q) if q else "1.000",
                bounds(q) if q else "—",
                c["preference_errors"],
                c["top_errors"],
            ]
        )
    table(
        ["Predictor", "Mean KL", "Ratio", "95% interval", "Choice", "Top"],
        entries,
        [155, 76, 58, 109, 60, 48],
        19,
        9.1,
        (6,),
    )
    cap(
        "Choice and Top count disagreements with the edited response in 768 site-prompt observations. Mean KL is in nats. Ratios pool site means geometrically. Intervals resample whole four-prompt scenarios within each task combination 10,000 times."
    )

    def measure(k):
        return pct(one(new_eff, metric=k, block="all")["mean"])

    para(
        f"Both questions moved toward their respective donors in {measure('joint_both_gains')} of site-version cases, compared with {measure('random_both_gains')} for an equally long random direction. Among initially correct questions, {measure('joint_switch')} switched under the joint patch and {measure('own_switch')} under that question’s own patch. Each projected change can encode both fields. These are two separate continuations."
    )
    rel = one(new_ratios, method="tail_matched", ref="motion", metric="kl")
    delete = one(new_sens, ref="raw", unit="scenario")
    para(
        f"Downstream matching beat ordinary curvature at all four sites. Its KL ratio to motion alone was {ratio(rel)} ({bounds(rel)}). After seeing these results we removed one scenario at a time. The ratio to ordinary ranged from {float(delete['minimum_without']):.3f} to {float(delete['maximum_without']):.3f}. The lower KL coexisted with one more two-answer preference error."
    )
    divider(
        [
            ("Transfer plan", "docs/composition-plan.md"),
            ("New prompts", "results/composition-prompts.json"),
            ("Estimates", "results/scale-composition-ratios.csv"),
        ]
    )
    end()


def last():
    begin(12, "Assessment   /   related work", "What the evidence supports")
    sub("A fixed frame can win for a simple reason")
    para(
        f"The factorized fit reduced semantic KL by {pct(1 - float(F1['ratio']))}. Motion alone gave a comparable gain with no curvature measurement. The factorized fit raised natural-text KL by {pct(float(result('factor', suite='natural')['ratio']) - 1)}. This evidence favors testing displacement concentration before interpreting a good basis as a property of the model."
    )
    sub("Holding every component length fixed")
    a = result("tail_matched", subset=models[1])
    b = result("tail_matched", subset=models[1], suite="natural")
    para(
        f"The local matched rule missed the planned semantic threshold. In the exploratory downstream test, the {local('prediction recorded before Mistral', 'docs/second-family.md')} held for both panels. Mistral ratios were {ratio(a)} ({bounds(a)}) on semantic prompts and {ratio(b)} ({bounds(b)}) on text. This checks a second checkpoint on the same cases. Across both models the corresponding earlier-block ratios were {r('tail_matched', subset='earlier')} and {r('tail_matched', subset='earlier', suite='natural')}."
    )
    para(
        f"Mean semantic KL was {float(T1['baseline']):.2e} nats for ordinary and {float(T1['mean']):.2e} for downstream matched. On natural text it was {float(T2['baseline']):.2e} and {float(T2['mean']):.2e}. These arithmetic means weight large losses heavily. We tested two base models, one 4D space per site and panel, short contexts and a small set of tasks. The method needs extra training passes. Nothing here establishes a unique semantic basis, cheaper inference or higher task accuracy."
    )

    sub("Related work and reproducibility")
    para(
        "Behavioral Compositionality [1] compares learned SAE directions with sum-preserving rotations and fits effects over subsets. Here the response statistic is the sum of singleton changes at the full edit. Work on Hessian-based basis learning [2] and output Fisher geometry [3] supplies close precedents. We build on harmonic and design results [4–6]. Binding interventions [7] and cross-unit curvature [8] also have precedents. Frame optimization [9], compound matrices [10] and additive steering [11] also precede this study. We found no exact match for the fixed-total bound or the three scalar bounds together. A targeted search cannot establish priority."
    )
    refs = [
        (
            "[1] Ma, Mei and Sala. Behavioral Compositionality of Sparse Autoencoder Representations.",
            "https://arxiv.org/abs/2610.21261",
        ),
        (
            "[2] Ba et al. Sparse additive function decompositions facing basis transforms.",
            "https://arxiv.org/abs/2403.15563",
        ),
        (
            "[3] Wang et al. FishBack, on pullback Fisher geometry for activation steering.",
            "https://arxiv.org/abs/2605.17231",
        ),
        ("[4] Dai and Xu. Spherical Harmonics.", "https://arxiv.org/abs/1304.2585"),
        (
            "[5] Dette and Grigoriev. E-optimal designs for second-order response surface models.",
            "https://arxiv.org/abs/1403.3805",
        ),
        (
            "[6] Dette et al. Optimal designs for regression with spherical data.",
            "https://arxiv.org/abs/1710.10526",
        ),
        (
            "[7] Dai, Heinzerling and Inui. Representational Analysis of Binding in Language Models.",
            "https://aclanthology.org/2024.emnlp-main.967/",
        ),
        (
            "[8] Asiaee. Causal Mechanism Reduction, on mechanism replacement for pruning and abstraction.",
            "https://arxiv.org/abs/2602.24266",
        ),
        (
            "[9] Palmer, Bommes and Solomon. Algebraic Representations for Volumetric Frame Fields.",
            "https://arxiv.org/abs/1908.05411",
        ),
        (
            "[10] Bar-Shalom, Dalin and Margaliot. Compound matrices in systems and control theory.",
            "https://arxiv.org/abs/2204.00676",
        ),
        (
            "[11] Kang et al. Compositional Multilingual and Behavioral Attribute Steering.",
            "https://arxiv.org/abs/2609.08410",
        ),
    ]
    for a, b in refs:
        para(link(a, b), 8.9, 11.2, "Sans", teal, 2.9)
    divider(
        [
            ("Input revisions and data", "docs/scale-reproduce.md"),
            ("Prior work", "docs/scale-prior-art.md"),
            ("Earlier study", "activation-geometry.pdf"),
        ]
    )
    end()


for fn in [
    first,
    setup,
    main_table,
    semantic,
    controls,
    training,
    rotations,
    theorem,
    binary_page,
    extra,
    transfer,
    last,
]:
    fn()
C.save()
