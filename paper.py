"""Build a research report from the public CSVs, using embedded fonts and vector artwork."""

import csv
import math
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
    return name.replace("Qwen2.5-", "Qwen ").replace("SmolLM2-", "SmolLM2 ")


def pct(x):
    return f"{100 * float(x):.1f}%"


def effect(x):
    return pct(abs(1 - float(x))) + (" lower" if float(x) < 1 else " higher")


def ratio(r):
    return f"{float(r['estimate']):.3f}"


def interval(r):
    return f"{float(r['lo']):.3f} to {float(r['hi']):.3f}"


def link(label, url):
    return f'<link color="#006B63" href="{url}">{label}</link>'


def local(label, file):
    return link(label, base + "/blob/main/" + file)


cells = read("cells")
contrasts = read("contrasts")
models = list(dict.fromkeys(r["model"] for r in cells))


def comb(s):
    return sum([read(n + "-" + s) for n in models], [])


def stat(method, baseline="pca", metric="kl", subset="all", group="replication"):
    return one(
        contrasts,
        group=group,
        subset=subset,
        key=metric,
        method=method,
        baseline=baseline,
    )


def crows(method, group="replication"):
    return where(cells, method=method, group=group)


methods = ["pca", "jac", "motion", "raw", "normal", "paired", "factor"]
labels = [
    "PCA",
    "Jacobian",
    "Motion only",
    "Raw curvature",
    "Normal curvature",
    "Paired",
    "Factorized",
]
primary = stat("paired")
normal = stat("normal")
sens = one(read("sensitivity"), method="paired", subset="all")
sites = len(models) * 4
train = where(comb("certificates"), split="train")
quadratic = comb("weighted-certificates")
weighted = [r for r in quadratic if r["method"] != "normal"]
gs = read("geometry-summary")
direct = comb("shared")
cs = read("corner-summary")
initial = stat("paired", subset="initial") if len(models) == 4 else primary
larger = stat("paired", subset="larger") if len(models) == 4 else None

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
target = Path(os.environ.get("PAPER_PATH", "activation-geometry.pdf"))
# Use the issue date for reproducible builds.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1797699600")
C = canvas.Canvas(str(target), pagesize=(612, 792), invariant=1, pageCompression=1)
C.setTitle("When do activation edits add up?")
C.setAuthor("Festyve / Activation geometry research notes")
C.setCreator("Activation geometry study / paper.py")
C.setSubject("Predicting joint activation edits at four depths in four language models")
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
    size = 24 if num != 1 else 29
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
        "Research report    /    19 December 2026    /    AI-assisted, unreviewed",
        "Sans",
        8.1,
        gray,
    )
    text(X + W, 766, str(page_no).zfill(2) + "    /    08", "Bold", 8.1, gray, 1)
    C.showPage()


def subscripts(s):
    s = (
        s.replace("ₓ", "<sub>x</sub>")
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


def para(s, sz=12.2, leading=15.5, font="Text", c=ink, after=8, left=0):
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


def signed(x):
    return f"{x:+.2f}"


begin(
    1,
    "Empirical study   /   mechanistic interpretability",
    "When do activation edits add up?",
)
para(
    "Testing local geometry against joint interventions in language models",
    13.4,
    18,
    "Sans",
    teal,
    15,
)
para(
    "<b>Abstract.</b> We ask whether decomposing one activation edit into four directions lets us predict its effect by adding the four individual responses. We distinguish curvature that survives output rescaling from disagreement over which rescaling to use. A donor-aware predictor fits axes to the observed distribution of edits. Small numerical certificates bound the best training loss for both objectives. We evaluate frozen axes with full forward passes, including the next-token softmax."
)
para(
    f"In {sites} model-by-depth settings on a new sample of 512 articles, the paired donor-aware fit produced <b>{effect(primary['estimate'])} KL divergence than principal component analysis (PCA)</b> on the prespecified pooled measure. The ratio was {ratio(primary)} with a 95% paired interval of {interval(primary)}. The fit won at {primary['wins']} of {sites} sites. This measures prediction of intervened distributions. It gives no estimate of task accuracy or semantic disentanglement."
)
para(
    f"The paired fit had no clear advantage over raw curvature, with a ratio of {ratio(stat('paired','raw'))} ({interval(stat('paired','raw'))}). The factorized variant had the lowest pooled ratio versus PCA at {ratio(stat('factor'))}. Directly fitting the stricter scale criterion changed held-out local interaction loss by less than 0.25% at every site."
)
sub("What the experiment changes")
para(
    "Each model reads two different passages. At the final token of one, we project the difference between their normalized MLP inputs onto four fixed principal components. Every method receives this same projected edit. Only its decomposition into singleton edits changes."
)
top = y + 7
for x, t in [
    (X, "ONE FIXED EDIT"),
    (237, "FOUR SEPARATE EDITS"),
    (433, "PREDICTION TEST"),
]:
    text(x, top, t, "Bold", 8.1, gray)
for a in [0, 1, 2, 3]:
    yy = top + 20 + a * 14
    line(186, top + 41, 222, yy, light, 0.9)
    line(374, yy, 408, top + 41, light, 0.9)
    dot(227, yy, teal, 2.2)
    dot(368, yy, teal, 2.2)
    text(297, yy + 3, "direction " + str(a + 1) + " alone", "Sans", 8.4, ink, 0.5)
text(X, top + 37, "Donor difference", "Strong", 12.5)
text(X, top + 53, "inside a 4D space", "Text", 12)
text(430, top + 37, "Sum the responses", "Strong", 12.3)
text(430, top + 53, "Compare with joint", "Text", 12)
line(X, top + 76, X + W, top + 76)
y = top + 87
sub("Three questions that require separate evidence")
para(
    "<b>Can scaling erase interaction?</b> In three or more dimensions, allowing different scale derivatives for each pair can hide an inconsistency. We give an exact least-squares test and a sufficient bound for approximate additivity across a region."
)
para(
    "<b>Did the optimizer miss a better frame?</b> We use a spectral bound and a quadratic certificate on fourth-order tensors to quantify how much training performance could still improve."
)
para(
    "<b>Do the axes predict unseen changes?</b> We compare seven frames on natural text. The donor-aware fit uses raw local curvature. Its performance cannot establish that correcting for output scale helps."
)
cap(
    link("Public code, numerical results and verification scripts", base)
    + "   /   "
    + local("Mathematical appendix", "docs/theory.md")
    + "   /   "
    + local("Prior art", "docs/prior-art.md")
)
end()

begin(2, "Theory   /   01", "One scale must work for all directions")
para(
    "Let y(x) be a nonzero vector output under a d-dimensional intervention. A positive scalar gain may be a nuisance, as when normalization occurs before readout. Write q = y / ‖y‖. An additive lift is a positive multiple s(x) q(x) that is a constant plus a sum of one-variable functions. Fix one frame across contexts, with a separate scale for every context."
)
sub("The pointwise criterion")
para(
    "Subscripts denote derivatives. Define the tangent Tᵢ = ∂ᵢq, its Gram hᵢⱼ = ⟨Tᵢ,Tⱼ⟩ and Bᵢⱼ = ∂ᵢ∂ⱼq + hᵢⱼ q. These B vectors are perpendicular to q. Write gᵢ = ∂ᵢ log s. The least possible squared mixed curvature of the lift, divided by its squared norm at the evaluation point, is"
)
eq(
    "E<sub>shared</sub>  =  min<sub>g</sub>   ∑<sub>i &lt; j</sub>  ‖ Bᵢⱼ + gᵢ Tⱼ + gⱼ Tᵢ ‖² ."
)
para(
    "<b>Reason.</b> Set s = 1 at the point. The product rule leaves exactly the vector in the display after projection away from q. Set each mixed second derivative of s to hᵢⱼ to remove the radial component. An exponential of a quadratic realizes these derivatives and any first derivatives simultaneously. One d-variable least-squares problem therefore suffices."
)
sub("Two relaxations and a counterexample")
para(
    "The normal loss removes every tangent from each mixed response. The pair loss removes just Tᵢ and Tⱼ. Shared scaling forces the same gᵢ to appear whenever coordinate i occurs. Thus normal ≤ pair ≤ shared, with equality for two dimensions."
)
para(
    "Use five orthonormal output vectors e₀ through e₄. Set y = e₀, yᵢ = eᵢ and yᵢᵢ = i e₄ for i = 1, 2, 3 at the origin of a quadratic map. Let the only nonzero mixed derivative be y₁₂ = e₂. Pair 12 needs g₁ = −1. Pair 13 needs g₁ = 0. Optimizing jointly leaves a residual of 1/2. The distinct diagonal curvatures fix the normal axes up to signs and permutations."
)
table(
    ["Mixed derivative", "Normal loss", "Pair loss", "Shared loss"],
    [["Only y12 = e3", "0", "1", "1"], ["Only y12 = e2", "0", "0", "0.5"]],
    [183, 105, 103, 115],
    21,
    9.4,
    (2,),
)
cap(
    "Table 1. The first example shows why projection onto the entire tangent space can be too generous. The second isolates incompatible scalar corrections. The repository includes both as executable tests."
)
sub("A finite measurement")
para(
    "At the six 4D pair corners, fit a nonnegative weight to every normalized output, keeping the baseline at weight one. A singleton weight is reused across all three pairs containing that direction. After dividing the squared residual by step size to the fourth power, its limit is the displayed loss at full tangent rank. Independent weights instead give the pair loss."
)
end()

begin(3, "Theory   /   02", "A third coordinate changes the test")
para(
    "Suppose q is three times continuously differentiable on an open box and the first derivatives Tᵢ are linearly independent throughout. In a fixed frame with d ≥ 3, a positive additive lift exists on the box if and only if the shared loss vanishes everywhere there. The lift is unique up to a constant multiplier."
)
sub("Why pointwise compatibility can extend across a region")
para(
    "Write Rᵢⱼ for the vector inside the shared loss. For a full-rank tangent map its minimizer g is unique and continuously differentiable. Put Dᵢⱼ = ∂ⱼgᵢ + gᵢgⱼ − hᵢⱼ. Differentiate the defining equation for Rᵢⱼ in a third direction k and exchange i and k. When R is zero throughout the region, equality of third derivatives gives, after projecting away from q,"
)
eq("0 = (∂ᵢgₖ − ∂ₖgᵢ) Tⱼ − Dⱼₖ Tᵢ + Dⱼᵢ Tₖ .")
para(
    "Independence forces each coefficient to vanish. The first makes g the gradient of a function φ on the box. The others imply that s = exp(φ) cancels the radial components as well. All mixed derivatives of s q vanish, so each first derivative depends on just one coordinate. Integrating them proves the assertion. This specializes the classical Darboux compatibility equations [1]."
)
para(
    "<b>Failure in two dimensions.</b> On a small box about zero, let y(x,t) = (1, x, t + xt²). The pointwise score vanishes everywhere because the output and its two derivatives span the ambient space. But for an additive lift a y, the first two components require ∂ₜa = 0. The last requires ∂ₓ log a = −2t / (1 + 2xt), which depends on t. These requirements conflict."
)
para(
    "In a local affine chart the condition reduces to a conjugate net with coefficients depending on only one of the two direction indices. Substitution into the classical equations gives the exact compatibility implication. The estimate below tracks what survives when those equations have nonzero residuals."
)
sub("How errors accumulate")
para(
    "On a box about zero with ‖x‖₁ ≤ r, suppose the least singular value of T is at least μ &gt; 0. Let G and L bound |gᵢ| and ‖Tᵢ‖. Bound the residuals by ε and their derivatives in distinct third directions by η. Put δ = 2(η + Gε)/μ. Use the radial line integral of g as φ. The lifted output F = exp(φ) q then obeys"
)
eq(
    "‖ F(x) − F(0) − ∑ᵢ [F(xᵢ eᵢ) − F(0)] ‖ ≤ exp(Gr) r² [δ + (ε + δ + rδ(L + G)/2)/2] .",
    12.3,
)
para(
    "The same derivative identity bounds the curl and Dᵢⱼ by δ. The radial integral has gradient within rδ/2 of g in each coordinate. Comparing the integral along coordinate edges to the corresponding translated edges on the axes gives the displayed bound. See "
    + local("Appendix §§2–3", "docs/theory.md")
    + " for the proof."
)
cap(
    "Scope. This estimate uses uniform control of residual derivatives over a box. Sampled prompts cannot establish that control. All empirical conclusions below are pointwise or finite-intervention measurements."
)
end()

begin(4, "Theory   /   03", "Fitting axes and checking the optimum")
para(
    "Write U for an orthogonal frame, and P for the orthogonal projector onto matrices diagonal in that frame. As a fourth-order tensor P is the sum of the fourth tensor powers of the columns of U [2, 3]. A signed permutation leaves P unchanged."
)
sub("Projected curvature")
para(
    "Stack the normal Hessian matrices for all contexts and output components. Let A be their Gram operator on symmetric matrices, averaged over contexts. Twice the normal loss is tr(A) − ⟨A,P⟩. A common zero requires simultaneous diagonalization. If rank(A) exceeds d, even invertible oblique axes cannot work, since congruence preserves the dimension of the spanned space."
)
para(
    "Fit U by Jacobi plane rotations from four starts. For a lower bound, add to A any self-adjoint Z with zero fully symmetric part. This leaves ⟨A,P⟩ unchanged. P contains the identity direction. Bound the captured energy on its complement by the leading d − 1 eigenvalue sum there. The resulting upper bound on captured energy yields a lower bound on loss. No convergence assumption enters the certificate."
)
sub("Why the donor distribution enters")
para(
    "Let z be the projected donor displacement. Write H for the raw Hessian of the local block output f. The joint response and the sum of the singleton responses have the same linear term. Their first difference is"
)
eq("f(tz) − f(0) − ∑ᵢ [f(t uᵢ uᵢᵀ z) − f(0)] = (t²/2) H[(I − P)zzᵀ] + O(t³) .", 13.2)
para(
    "We minimize the mean squared leading coefficient divided by the squared baseline norm. The <b>paired</b> version couples a Hessian to its own donor displacement. The <b>factorized</b> version uses all training combinations of Hessian and displacement. Isotropic fourth moments would reduce the latter to a scaled ordinary mixed-curvature loss. Natural displacements need not be isotropic."
)
sub("A second numerical certificate")
para(
    "Use Q = I − P on traceless matrices and let Q₀ be the fitted projector. Every feasible difference D = Q − Q₀ is a fully symmetric tensor with vanishing contraction, a 25-dimensional space in 4D. Both projectors are idempotent, so D² + Q₀D + DQ₀ − D = 0. Add a symmetric multiplier times this zero constraint to the relative excess training loss."
)
para(
    "The resulting polynomial in the coordinates v of D is vᵀBv + gᵀv. For positive definite B, completing the square gives a lower bound of −gᵀB⁻¹g/4. A 26-by-26 semidefinite constraint supplies candidate multipliers. The verifier recomputes the inequality without the solver. Details and the eigenvalue correction for an indefinite block appear in "
    + local("Appendix §8", "docs/theory.md")
    + "."
)
cap(
    "These are floating-point bounds for training objectives in fixed subspaces. They do not bound the best downstream KL or establish that the fitted axes have semantic labels."
)
end()

begin(5, "Experiments   /   design", "A fixed edit and seven decompositions")
para(
    "At each checkpoint and block [4, 5], fit a centered PCA space without whitening. Test derivatives in 2D, 4D and 8D. Use 4D for finite edits. Block indices start at one."
)
table(
    ["Checkpoint", "Quarter", "Half", "Three quarters", "Last"],
    [
        [show(n)]
        + [
            str(r["block"])
            for r in where(cells, model=n, method="pca", group="original")
        ]
        for n in models
    ],
    [145, 80, 73, 131, 77],
    18,
    9.4,
)
sub("Sampling and chronology")
para(
    "<b>Original design.</b> Fit on 96 passages from 48 WikiText-2 validation articles. Test on 48 distinct test articles and 48 excerpts from eight Project Gutenberg books [6]. Tokenize up to a common word boundary and keep the last 32 tokens. Pair each input with a donor in its own split from a different document. We saw the initial results on Qwen 0.5B and 1.5B before proposing the paired and factorized variants."
)
para(
    "<b>Replication.</b> Freeze all axes. Sample 512 additional articles from the unused WikiText-2 training file, with 64 tokens per passage. Each random pair supplies a donor edit in each direction. This checks a new sample at a different context length. It does not imply exclusion from model pretraining. The "
    + local("replication plan", "docs/replication-plan.md")
    + " was recorded before these forward passes."
)
sub("What is scored")
para(
    "Modify only the last token’s normalized MLP input after attention. The skip connection stays fixed. Run each edit through the remaining layers, including the changed position’s own attention keys and values. At the source and final residual, measure squared distance to the true joint edit. For the final probability test, add the singleton differences to the baseline residual and then apply the actual RMSNorm, tied output head and full softmax. We use Kullback-Leibler divergence KL(true joint || predicted joint), in nats."
)
para(
    "Controls use PCA, the mean normalized Jacobian Gram, motion alone and the raw Hessian. Motion maximizes summed fourth powers of donor coordinates. We fit all rotations on the 96 original training cases."
)
sub("Uncertainty")
para(
    f"For each site, take the ratio of mean losses across the 512 passages. Pool the {sites} ratios with equal weight on the log scale. Resample 256 whole pairs 5,000 times using the same draws across all sites and methods. Intervals condition on the fitted axes and checkpoints. Paired versus PCA is primary. Further comparisons are descriptive and unadjusted."
)
end()

begin(6, "Experiments   /   replication", "Next-token error across model depth")
para(
    "Each dot compares the paired donor-aware fit with PCA on the 512 new passages. The line around each dot is a paired 95% percentile interval. Left of one means lower prediction error. Model depths are separate tests of the same passages."
)
forest = []
for n in models:
    for r in where(cells, model=n, method="pca", group="replication"):
        statrow = stat("paired", subset=n + "@" + r["block"])
        forest.append((n, r["block"], statrow))
x0 = 207
x1 = 455
lo = min(0.25, min(float(r["lo"]) for n, b, r in forest) * 0.92)
hi = max(1.5, max(float(r["hi"]) for n, b, r in forest) * 1.06)
xx = lambda q: x0 + (math.log(q / lo) / math.log(hi / lo)) * (x1 - x0)
rh = 15.9
top = y + 23
endchart = top + len(forest) * rh
for i in range(len(models)):
    if i % 2 == 0:
        box(X, top + i * 4 * rh, W, 4 * rh, "#F1F6F5")
for tick in [0.031, 0.063, 0.125, 0.25, 0.5, 1, 2, 3, 4]:
    if not lo <= tick <= hi:
        continue
    z = xx(tick)
    line(
        z, top, z, endchart, gray if tick == 1 else "#D4DFDF", 1.1 if tick == 1 else 0.5
    )
    text(z, top - 7, str(tick), "Sans", 8, gray, 0.5)
text(X + 5, top - 7, "Model", "Bold", 8.3, gray)
text(183, top - 7, "Block", "Bold", 8.3, gray, 1)
text(X + W - 6, top - 7, "KL ratio", "Bold", 8.3, gray, 1)
for i, (n, b, r) in enumerate(forest):
    z = top + (i + 0.5) * rh
    if i % 4 == 0:
        text(X + 5, z + 3, show(n), "Bold", 8.6)
        line(X, z - rh / 2, X + W, z - rh / 2, "#D4DFDF")
    text(181, z + 3, b, "Mono", 8.5, gray, 1)
    col = teal if float(r["estimate"]) < 1 else ochre
    a, mid, b = [xx(float(r[k])) for k in ["lo", "estimate", "hi"]]
    line(a, z, b, z, col, 1.2)
    dot(mid, z, col, 3)
    text(X + W - 6, z + 3, ratio(r), "Bold", 8.9, col, 1)
line(X, endchart, X + W, endchart)
y = endchart + 10
cap(
    "Figure 1. Geometric mean of site ratios "
    + ratio(primary)
    + " (95% interval "
    + interval(primary)
    + "). Horizontal scale is logarithmic. Site intervals are descriptive."
)
if larger:
    para(
        f"The initial two models yielded a ratio of {ratio(initial)} ({interval(initial)}). On Qwen 3B and SmolLM2 1.7B, whose outcomes were unseen when choosing the follow-up, the ratio was <b>{ratio(larger)} ({interval(larger)})</b>, with {larger['wins']} wins in eight sites."
    )
sub("How much depends on a few examples?")
if "Qwen2.5-3B" in models:
    para('At Qwen 3B block 9, two reciprocal pairs accounted for 66.2% of the PCA loss. Full Transformers passes reproduced the eight selected outlier KL values to within 0.013% relative error. We retained all observations.')
para(
    f"The paired fit had lower KL on {pct(sens['win_fraction'])} of individual site-passage comparisons. The median per-comparison ratio was {float(sens['typical_ratio']):.3f}. Omitting one reciprocal pair at a time moved the pooled estimate between {float(sens['min_leave_one_out']):.3f} and {float(sens['max_leave_one_out']):.3f}. Omitting the largest 1% of the two methods’ maximum errors within each site gave {float(sens['trimmed_ratio']):.3f}. These checks were added after inspecting the initial models."
)
para(
    f"The median projected edit retained {pct(sens['median_edit_share'])} of the full donor difference’s squared length. Generalization to arbitrary replacements remains open."
)
end()

begin(7, "Experiments   /   controls", "Where the benefits come from")
para(
    "The comparisons below use identical donor edits within each site. The projected-curvature objective and the donor-aware objectives answer different questions. A smaller ratio indicates a more accurate singleton approximation than PCA on that endpoint."
)
rows = []
for i, m in enumerate(methods[1:], 1):
    s = stat(m)
    rows.append(
        [
            labels[i],
            ratio(stat(m, metric="local_err")),
            ratio(stat(m, metric="tail_err")),
            ratio(s),
            interval(s),
            str(s["wins"]) + "/" + str(sites),
        ]
    )
table(
    ["Method", "Local", "Final", "KL", "95% interval for KL", "KL wins"],
    rows,
    [126, 54, 54, 52, 149, 71],
    21,
    9.1,
    (5,),
)
cap(
    "Table 2. Frozen-frame replication. Local and final columns use squared state error at the edited block and final residual. KL compares full-vocabulary next-token probabilities. Each ratio pools within-site ratios on the log scale."
)
sub("How much does scale correction explain?")
raw = stat("normal", "raw")
small = where(cs, method="normal", step="0.001")
full = where(cs, method="normal", step="1")
tight = arr(where(quadratic, method="normal"), "rel_gap")
ev = arr(gs, "least_eigenvalue_ratio")
align = arr(where(gs, d=4), "alignment")
para(
    f"Comparing the normal fit directly to the raw Hessian fit gives a KL ratio of <b>{ratio(raw)}</b> ({interval(raw)}). In the original 4D finite-corner test, the median site-level shared-to-pair residual ratio was {np.median(arr(full, 'shared_over_pair')):.3f} at one fitted standard deviation per coordinate. At 0.001 standard deviations the typical relative discrepancy from the differential limit was {100 * np.median(arr(small, 'median_abs_rel')):.4f}%."
)
para(
    f"On the original test sets, the minimum over sites and dimensions of the smallest-to-largest normal Gram eigenvalue ratio was {min(ev):.4g}. This indicates full numerical rank on the chosen subspaces, incompatible with exact additivity even for oblique axes. Conditioning and measurement precision remain important."
)
sub("Optimization and stability checks")
para(
    f"The maximum relative gap to the normal lower bound was {max(tight):.2g} for 4D (quadratic bound) and {max(arr(where(train, d=8), 'rel_gap')):.2g} for 8D (spectral bound). Across {len(weighted)} displacement-aware objectives the largest gap was {max(arr(weighted, 'rel_gap')):.2g}. Ratios use fitted loss as denominator. Solver-independent verifiers accompany the results."
)
para(
    f"Resampling 48 fitting articles 64 times while fixing the PCA space gave a median matched squared cosine of {np.median(align):.4f} for normal 4D axes, taking the median over site medians. This does not include uncertainty from selecting the space itself."
)
cap(
    f"Post hoc check. Directly minimizing the shared-scale objective after inspecting three models gave a maximum remaining training gap of {pct(max(arr(direct, 'rel_gap')))}. The held-out comparison on page 1 uses local losses only. See "
    + local("Appendix §9", "docs/theory.md")
    + "."
)
end()

begin(8, "Interpretation   /   references", "What the evidence supports")
orig = stat("normal", group="original")
pbooks = stat("paired", group="books")
pw = stat("paired", group="wiki")
pa = stat("paired", "motion")
early = stat("paired", subset="early")
last = stat("paired", subset="last")
dis = stat("paired", metric="mismatch")
para(
    f"<b>The original test was mixed.</b> The normal fit won {orig['wins']} of {sites} sites against PCA on 96 held-out passages, with pooled KL ratio {ratio(orig)} ({interval(orig)}). On Qwen 1.5B the normal fit lost at all three earlier sites. That result motivated displacement weighting. On the original articles and books the paired fit gave ratios of {ratio(pw)} and {ratio(pbooks)}, respectively. Only eight books contribute to the latter."
)
para(
    f"<b>Replication.</b> In the new articles, comparing the paired fit directly with the motion-only control gave {ratio(pa)} ({interval(pa)}). Against PCA the ratio was {ratio(early)} before the last block and {ratio(last)} at the last block. The difference in argmax disagreement was {signed(100 * float(dis['estimate']))} percentage points ({signed(100 * float(dis['lo']))} to {signed(100 * float(dis['hi']))}). These secondary outcomes describe the same correlated observations."
)
if "Qwen2.5-3B" in models:
    tr = one(
        read("transmission"),
        model="Qwen2.5-3B",
        method="paired",
        block=9,
        group="original",
    )
    para(
        f"<b>One reversal.</b> At Qwen 3B block 9 on the original sample, the paired-to-PCA error ratio was {float(tr['source_ratio']):.3f} immediately after the MLP. The ratio reached {float(tr['last_ratio']):.3f} at the final residual and {float(tr['kl_ratio']):.3f} after the probability readout. This descriptive example cannot attribute the reversal to any individual later component."
    )
baseline = np.mean(arr(crows("pca"), "kl"))
actual = np.mean(arr(crows("paired"), "kl"))
plain = np.mean(arr(crows("pca"), "clean_kl"))
para(
    f"<b>Absolute scale.</b> Across replication sites and passages the mean KL was {plain:.5f} nats using the unedited output, {baseline:.5f} for PCA and {actual:.5f} for the paired fit. Ratios of these arithmetic averages weight large-error sites more heavily than the main geometric summary."
)
sub("Limitations and relationship to prior work")
para(
    "Fitting data are limited. Edits can leave the natural activation distribution. Three checkpoints share the Qwen family. The added replication changes both context length and donor sampling. Its intervals account for sampling article pairs alone. All edits target the last token. No claim follows about generation over several tokens, semantic identity or arbitrary subspaces."
)
para(
    "The Hessian penalty [7] and sparse additive decompositions [8] already use mixed derivatives or basis changes. The Local Interaction Basis [9] also optimizes neural coordinates. Behavioral Compositionality [10] tests how SAE coalitions combine under rotation controls. Here we ask how closely a local loss can be optimized, how it changes under shared rescaling, and whether weighting by donor motion predicts unseen edits. There is no head-to-head SAE benchmark in this study."
)
sub("References and reproducibility")
ref = [
    (
        "1",
        "Doliwa. Bäcklund transformations as integrable discretization, §3.2.",
        "https://ocnmp.episciences.org/12932/pdf#page=10",
    ),
    (
        "2",
        "A variational method for generating n-cross fields using higher-order Q-tensors, Thm. 4.2.",
        "https://arxiv.org/abs/1909.00922",
    ),
    (
        "3",
        "Algebraic Representations for Volumetric Frame Fields.",
        "https://arxiv.org/abs/1908.05411",
    ),
    ("4", "Qwen2.5 base models.", "https://huggingface.co/Qwen/Qwen2.5-3B"),
    ("5", "SmolLM2 base model.", "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B"),
    (
        "6",
        "WikiText-2 raw and public-domain editions from Project Gutenberg.",
        "https://huggingface.co/datasets/Salesforce/wikitext",
    ),
    ("7", "The Hessian Penalty.", "https://arxiv.org/abs/2008.10599"),
    (
        "8",
        "Sparse additive function decompositions facing basis transforms.",
        "https://arxiv.org/abs/2403.15563",
    ),
    ("9", "The Local Interaction Basis.", "https://arxiv.org/abs/2405.10928"),
    (
        "10",
        "Behavioral Compositionality of Sparse Autoencoder Representations.",
        "https://arxiv.org/abs/2610.21261",
    ),
]
for k, s, u in ref:
    if k == "6":
        t = (
            link("WikiText-2 raw", u)
            + " and "
            + link("Project Gutenberg editions.", "https://www.gutenberg.org/")
        )
    else:
        t = link(s, u)
    para("[" + k + "]  " + t, 9.3, 11.8, "Sans", ink, 1.8)
y += 7
cap(
    local("Reproduction guide", "docs/reproduce.md")
    + "   /   "
    + link("Experiments and data", base + "/tree/main/results")
    + "   /   "
    + local("Novelty review and caveats", "docs/prior-art.md")
)
end()
C.save()
