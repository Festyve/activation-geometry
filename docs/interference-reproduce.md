# Reproduce the steering interference pilot

Run commands from the repository root with Python 3.11. No remote model code or paid API is used. Analysis only requires NumPy and SciPy. Plotting uses Matplotlib. Executing the models uses CPU, PyTorch, safetensors, tokenizers and PyArrow.

## Check the released observations

```sh
python -m pip install numpy scipy matplotlib
python -m conflict.report
python -m conflict.diagnostics
python -m conflict.cross
python -m conflict.fresh
python -m unittest conflict.test_audit
python -m conflict.figure
python -m conflict.explorer docs/steering-interference.html
```

The four analysis programs read the released [per-direction scores, prompt margins and text outcomes](../results/interference). They rewrite the summary CSVs. The tests independently enumerate the two-question outcomes, check ranks against literal repetition, test ties, check vocabulary splits and compare forecasts from the separate runs. One bootstrap convention treats a concept draw as adding all incident directed pairs, weighted by the other endpoint multiplicity. Sampling uses 5,000 draws of 24 concepts with replacement. Self-pairs are always excluded. Each draw recomputes the top quarter. Ties at the budget boundary get fractional weight. The interval columns are percentile limits. Omission columns report extrema over all 24 single-concept deletions. The hand-written categories, text, models and fitted edits are fixed. These intervals measure sensitivity to the composition of this small panel and give no population guarantee.

## Model runs

Install the [pinned dependencies](../requirements.txt). The download script checks SHA-256 against [checkpoint digests](../results/weights.json) and the existing corpus manifests. The shared fetch command also verifies the older study's corpora. This pilot uses only the two listed checkpoints and WikiText-2 test for collateral effects. Set ROOTDIR to a writable weights directory. Keep the same ROOTDIR in every command. Run one model at a time on a memory-constrained machine.

```sh
python -m pip install -r requirements.txt
export ROOTDIR="$PWD/weights"
mkdir -p "$ROOTDIR" results/interference
python fetch.py --download --model Qwen2.5-0.5B --model SmolLM2-1.7B
for model in Qwen2.5-0.5B SmolLM2-1.7B
do
    python -m conflict.check "$model"
    python -m conflict.develop "$model"
    python -m conflict.calibrate "$model" test transfer repeat
    python -m conflict.measure freeze "$model" test transfer repeat
    python -m conflict.measure measure "$model" test transfer repeat
    python -m conflict.collateral "$model" transfer repeat
    python -m conflict.diagnostics "$model"
    python -m conflict.cross "$model"
    python -m conflict.fresh freeze "$model"
    python -m conflict.fresh measure "$model"
    python -m conflict.collateral "$model" fresh
done
```

Follow with the analysis commands. Regeneration overwrites result files in the checkout. Use a clean checkout for comparisons. The public forecasts are versioned before their outcomes at [6d88263](https://github.com/Festyve/activation-geometry/commit/6d88263) and [2a0a21f](https://github.com/Festyve/activation-geometry/commit/2a0a21f). Tiny float differences between hardware and batching configurations can affect ties. The Qwen development pair files used the nine original methods at [893871c](https://github.com/Festyve/activation-geometry/commit/893871c). To regenerate those with the current superset, substitute `dev` for `test` in the calibration, freeze and measure commands. No test pair data enter the main composer. The commit history documents successive exploratory decisions.

## What the code measures

1. [Library](../conflict/library.py). Each contrast has two categories and a fixed preferred side. Twenty-four contrasts form the test library. Each vector is the difference of mean post-block-18 final-token states across eight paired demonstrations. An example gives two options, the selected category and an example answer. Both orders enter. The contrast captures labels, copying, preferences and lexical associations together. The transfer panel uses four word pairs for extraction, four for calibration (A) and four for evaluation (B). Each evaluation word pair appears on one template in both orders. The repeat panel uses one word per pole throughout and changes prompt frames. Repeated-word and transfer runs also differ in strength. No example is removed for poor steering.
2. [Calibration](../conflict/calibrate.py). Let m be the target logit minus the alternative and v the post-block intervention. Get the derivative of m with respect to an added vector on each of eight calibration prompts, at zero and at v. The main prediction for harm to i from j is the negative mean of the gradients at vᵢ dotted with vⱼ. It is a directional derivative. Large changes, differing test contexts and uneven singleton margins all limit its utility. The main score alone takes one backward evaluation per calibration prompt and needs only a mean gradient plus the vector per concept. The full study also evaluates four isotropic partner probes and extra baselines. No speedup over actually evaluating a small number of pairs is established.
3. [Controls and repairs](../conflict/compose.py). Risk baselines rank by negative cosine, partner-to-recipient length, singleton fragility, negative cosine of mean unembedding contrast with the partner, and negative normalized logit Gram. The static Gram approximates the logit Jacobian on four common contexts with symmetric differences, then uses a positive-part ridge allocation and simplex projection. This is an adaptation of [IAA](https://aclanthology.org/2026.findings-emnlp.1024/), with no dynamic scaling. The clean control substitutes gradients at zero. Smoothed scores use mean gradients and mean drift from two sign-paired random directions. Scores ending in `_drop` use mean margin change. Other gradient scores use average positive loss of sigmoid preference with temperature 0.75.
4. In the main repair, weight each endpoint gradient by p(1−p) for p = sigmoid(m/0.75), then average with normalized weights. Let uᵢ be the resulting unit direction. Request a displacement along uᵢ large enough to offset the predicted mean weighted harm from j, clipping to [0, 0.2‖vᵢ‖]. For both endpoints solve the two linear inequalities for a minimum-length step. The solution uses the binding constraint if one suffices, otherwise the inverse of the two-direction Gram. The implementation clips near-collinear cosines for stability. Add the step to the sum and restore the original pair norm. The norm restoration and model nonlinearity preclude any exact guarantee. The equal-angle control uses that same angular change from the sum but splits the correction direction equally. It tests allocation, since the size still depends on the pair.
5. Independent controls make a 10% step in u, replace the vector with its mean gradient at the endpoint or at zero, use the normalized output row difference, or mix equal unit parts of the clean gradient and original vector. Normalize each to the original singleton length and each pair to the raw sum length. Changes in overall wins can reflect different starting abilities. [Retuned singles](../conflict/diagnostics.py) separate the improvement before pairing from the residual after adding a partner. Counts in the primary prevention file always reference the original singleton.
6. [Scoring](../conflict/measure.py). Each directed pair has eight comparisons. A loss means a strictly positive original singleton margin became nonpositive. Both-success equals the product of the two empirical rates per pair averaged over all pairs. This enumerates all 64 combinations of questions, with no assumption about independence of the resulting measurements. [Collateral effects](../conflict/collateral.py) use two unrelated prompts per pair shared across methods. Each of 24 WikiText articles appears 23 times. Report clean-to-edited KL over the full vocabulary, top-token changes and the increase in next-token negative log likelihood. No task utility is assigned to these unrelated changes.
7. [Crossed audit](../conflict/cross.py). A and B name two word lists. The first letter denotes the words in the calibration prompt. The second denotes the two output rows defining the margin. Compare all four choices against both fixed evaluation sets. A/A on B reproduces the original forecast. Mixed cells use artificial readouts. [Fresh vocabulary](../conflict/fresh.py) uses two additional examples per pole (C). It compares the average capture of A and B individually to half mixtures, pooling and projection off the span of calibration unembedding contrasts. In the fresh tables `solo` uses the pool, `original` uses A, and the gradient and blend controls use the pool. The C panel shares the test concepts and templates. It includes close variants of earlier words.

## Numerical checks

The last-token implementation differentiates through the remaining six blocks including attention, MLP, final normalization and output rows. Causal attention makes the prefix independent of the final-token edit. [The check](../conflict/check.py) compares seven development contexts per model against the separate NumPy engine and checks an input derivative by central difference. Maximum absolute margin errors were below 0.000017 and relative derivative errors below 0.0025. This tests the implementation at the selected depth. It cannot certify semantic validity.
