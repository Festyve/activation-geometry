# When do activation edits add up?

**A study of what activation decompositions measure** · December 2026 · AI-assisted, unreviewed research

[Read the 12-page report](activation-geometry-7b.pdf) · [Reproduce the 7B study](docs/scale-reproduce.md) · [Novelty audit](docs/scale-prior-art.md) · [Earlier four-model report](activation-geometry.pdf)

If we split one activation edit into four orthogonal pieces, how well does the sum of the four effects predict the model's response to the full edit? A basis can look good simply by putting most of the change on one axis. We tested this explanation and then compared predictions while keeping the total, **every component length and every pairwise angle fixed**.

## Can letter scores forecast behavior in a generated reply?

[Read the 7B instruction-model study](docs/behavior.md) · [Compare answer encodings](docs/behavior-ceiling.md) · [Frozen forecasts](https://github.com/Festyve/activation-geometry/tree/28743da/results/behavior) · [Reproduce offline](docs/behavior-reproduce.md) · [Result tables](results/behavior)

We changed the letters used by an interference predictor, held the interventions fixed and collected 4,896 free replies on SQuAD 2.0 and BBQ. Matching the scored letters alone had **no consistent advantage** over matching the prompt letters alone. On Mistral's BBQ slice the matched rankings reached .865 correlation on two-choice margins. Before decoding, disagreement between the four predictions already limited their average correlation with any single downstream ranking to .646. Their average correlation with evidence caveats was −.375.

A simple hidden-state contrast better predicted the wording of replies in this sample. Only 17 of 48 sampled BBQ pairs with opposite marker labels showed the expected switch between withholding and naming a candidate in an exploratory AI review. All scores use small adapted evaluation slices. The two 7B models are 4-bit instruction checkpoints.

![Letter forecasts, transfer to generated replies and controlled three-option tests](answer-codes.png)

## Can we predict and prevent interference on new concepts?

[Read the steering study](docs/interference.md) · [Download the offline explorer](https://raw.githubusercontent.com/Festyve/activation-geometry/main/docs/steering-interference.html) · [Run the audit](docs/interference-reproduce.md) · [Raw data](results/interference)

We froze [2,208 directed predictions](https://github.com/Festyve/activation-geometry/commit/6d88263) before evaluating all 276 held-out pairs on two panels and two base models. On new answer words, reviewing the top quarter caught **29.0% of lost choices on Qwen2.5-0.5B and 33.2% on SmolLM2-1.7B**. The target was 40%. Repair prevented 8.2% and 10.0% of losses net. A simple independent blend performed better, with greater drift on unrelated text. The crossed follow-up showed that reusing the scored answer tokens explained much of the apparent forecast strength. These tests use separate forced-choice questions. The 7B geometry results below concern an earlier experiment.

![Held-out forecasts, readout sensitivity and preference retention](interference.png)

## Results at seven billion parameters

We used public unquantized Qwen2.5-7B and Mistral-7B-v0.3 at four depths each. The semantic study used 144 held-out reciprocal pairs on six tasks. The separate natural-text study used 192 passages from 96 additional WikiText articles. Every row below predicts the same joint edit using four singleton calls and a common clean state. The score is KL from the true edited next-token distribution to the predicted distribution over the full vocabulary. **Lower is better.** A ratio of one matches ordinary mixed-curvature minimization in the same four-dimensional subspace.

| Method | Semantic ratio [interval] | Sites won | Natural-text ratio [interval] | Sites won |
|---|---:|---:|---:|---:|
| Fixed factorized frame | 0.585 [0.514, 0.666] | 6/8 | 1.245 [1.025, 1.371] | 2/8 |
| Local fit at matched lengths | 0.989 [0.916, 1.051] | 3/8 | 0.847 [0.778, 0.901] | 8/8 |
| Displacement alone | 0.576 [0.508, 0.656] | 7/8 | 1.558 [1.236, 1.725] | 1/8 |
| Downstream fit at matched lengths | 0.831 [0.776, 0.884] | 7/8 | 0.819 [0.748, 0.884] | 7/8 |

The [two planned semantic comparisons](docs/scale-plan.md) use 97.5% intervals, the first two entries in the semantic column. The factorized method passed the specified threshold. Local matching missed it. The other intervals are descriptive 95% intervals. We used 10,000 paired draws and geometric averages of within-site ratios of mean KL. The draws shared the same reciprocal prompt pairs or article clusters across methods, sites and models. Intervals condition on the fitted spaces, templates and checkpoints. The panels differ in both text and intervention path.

![Prediction error relative to ordinary curvature and donor preference by task](scale-results.png)

### What explains the improvement?

- **The simpler explanation is compelling for the fixed frame.** The semantic KL ratio of factorized to displacement-only was 1.015 [0.967, 1.066]. Across all eight semantic sites the numerical lower bound on agreement between *any* pair of global optimizers exceeded 0.9986 in mean matched squared cosine. The two losses can therefore select nearly the same axes. The largest relative training optimality gap bound for ordinary curvature across both panels was below 1e−10. These [numerical certificates](docs/training-bounds.md) use floating point without interval arithmetic. They address empirical optimization only.
- **The stronger control transfers to Mistral.** The [downstream method](docs/scale-extension.md) used 20 extra finite-difference probes per training prompt and site, plus a rotation chosen separately for each edit. After seeing Qwen, we [predicted](docs/second-family.md) ratios below one on both Mistral panels. They were 0.823 [0.737, 0.910] and 0.803 [0.704, 0.901]. The same text was used for both models. Across the six earlier sites alone, the pooled ratios were 0.927 and 0.869. On natural text the ratio to the cheaper local matched fit was 0.967 [0.904, 1.026].
- **The behavior moved.** The common joint patch switched the preferred answer in 19.8% of initially correct two-answer cases, compared with 2.3% under equally long random patches in the same plane. Sentiment, bird versus fish, country versus city, and color binding drove the effect. Left versus right and relative size showed little shift. The median projection kept 6.6% of the donor difference's squared norm.
- **Practical impact is limited.** Mean semantic KL was 0.00003693 nats for ordinary curvature and 0.00002850 for downstream matching. The corresponding natural-text values were 0.001677 and 0.001206. These are unweighted arithmetic means and give different percentages from the planned geometric pooling rule. Ordinary curvature already predicted the edited two-answer preference on 2,303 of 2,304 semantic observations. Downstream matching recovered the remaining one. Top-token disagreements fell from seven to five on semantic prompts and from 21 to 18 on text. Better prediction does not make the common intervention more effective or imply better task accuracy.

[All ratios](results/scale-ratios.csv) · [Site-level data](results/scale-cells.csv) · [Answer effects](results/scale-effects.csv) · [Decision errors](results/scale-decisions.csv) · [Sensitivity checks](results/scale-sensitivity.csv) · [Training bounds](results/scale-optima.csv) · [Alignment](results/scale-overlap.csv)

## Transfer to prompts with two changing facts

After seeing both models, we selected the four tasks with appreciable shifts and [specified a new test](docs/composition-plan.md) on Mistral alone. Each of 48 [new records](results/composition-prompts.json) has two different versions and two questions. Both facts change. We add the two projected changes and apply that same sum to each question ending. The direction is reversed for the other version. All 192 prompts use the original fitted coordinates. We predicted lower downstream matched KL than ordinary curvature before this run.

- The downstream matched rule beat ordinary curvature at **all four depths**, with a pooled KL ratio of **0.721 [0.576, 0.870]**. Its ratio to motion alone was 0.789 [0.620, 0.964] and to local matching 0.918 [0.809, 1.044]. Relative to simply adding the original two effects it gave 0.237 [0.162, 0.335], using four calls versus two. These descriptive intervals use 10,000 draws of whole scenarios within task combinations. Omitting any one scenario gave ratios to ordinary between 0.647 and 0.756. The deletion check was added after the results.
- Both answers moved toward their donor in 66.9% of site-version cases, compared with 23.2% under random patches. Among cases where both questions initially preferred their labeled answers, both switched in 11.1% of cases versus 0.3% for the random control. This measures two separate continuations of the record. A change in the right direction does not require a switch.
- Across 768 site-prompt observations, downstream matching reduced the ratio of answer-margin MSE to 0.566 [0.475, 0.721]. Top-token disagreements dropped from eight to four. Two-answer preference errors increased from four to five. The assessment depends on what is being predicted.

[Paired estimates](results/scale-composition-ratios.csv) · [Intervention effects](results/scale-composition-effects.csv) · [Counts and absolute losses](results/scale-composition-cells.csv) · [Sensitivity](results/scale-composition-sensitivity.csv)

## What can a measurement identify?

1. **Changing the control changes the question.** Orthogonal column mixing that preserves the sum also preserves the second moment. For singleton sums it cannot change quadratic terms. A rotation in the input space fixing the total and all lengths can change them. Measured small-step powers for length-preserving, column and symmetrized column controls ranged over 1.999–2.001, 3.001–3.019 and 3.999–4.007 respectively across the two panels and models. [Derivation](docs/rotation-theory.md) · [Data](results/scale-orders.csv)
2. **When the full error vector is available**, a single calibration total suffices to recover the traceless Hessian at second order. In dimension d ≥ 3 the best worst-direction information per contrast is (d+1) / [2(d−1)(d+2)²]. Every optimum uses binary splits with prescribed lengths, about 70.4% and 29.6% of squared length in 4D. Finite calibration on one perpendicular total used 25 additional calls. Ordinary unrestricted central differences used 20 and had lower pooled KL on both panels. [Proof and scope](docs/fixed-total.md)
3. **When only a scalar squared error is available**, an arbitrary rank-r traceless target needs exactly r(r−1)/2 binary measurements and at least r−1 different total directions under the stated oracle model. A single spectral construction attains both bounds and minimizes worst-case bounded noise. That means six tests and three directions for four nonzero orthogonal components. The identity was checked on 11,520 model-derived quadratic scores, plus synthetic cases in dimensions 2 to 12. [Proof](docs/binary.md) · [Numerical checks](results/scale-binary-check.csv)
4. **When only projections can be queried**, 2r probes beyond baseline are necessary and sufficient to extrapolate a response of polynomial degree r. Chebyshev interpolation gives the sharp bounded-noise amplification. A four-call signed estimate improved on simple addition on identical inputs but was poor for semantic prompts. Allowing probes along the target itself changes the problem. [Projection argument](docs/projections.md)

A separate [finite-step check on Mistral](results/scale-binary-steps.csv) used 12 prompts per panel across four depths and three decompositions. With full-sized positive edits, the six rotated tests had 6.90% relative absolute error on semantic examples and 9.17% on natural text. Summing the six original pair errors gave 5.73% and 14.57%. At one-sixteenth scale, the rotated errors fell to 1.52% and 0.52%. Averaging losses over the two signs at that scale gave 0.063% and 0.024% for the corresponding symmetric targets. This doubles the measurement budget.

![Reconstruction errors across five intervention scales](binary-results.png)

These are distinct measurement problems. The observation types, information available during fitting and call counts differ. The experiments do not establish a uniquely privileged semantic frame. Direct evaluation of a joint response, when permitted, takes one model call.

## Reproduce the scaled study

With Python 3.11, the released predictions, numerical certificates and summaries can be checked without any checkpoint. The [reproduction guide](docs/scale-reproduce.md) also describes model inference, reference checks, exact pinned versions and rebuilding the figures and PDF.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python scale_audit.py
python scale_analysis.py
python scale_secondary.py
python scale_certificate.py
python binary.py
python binary_summary.py
python composition_analysis.py
```

The primary sampling plan and extensions were recorded in Git and have no independent registration. Qwen and Mistral reproduced the reference top token on all 32 full-sequence checks combined. Across the two main panels, 92,160 prediction rows include repeated methods and correlated depths. They are not independent samples. The new 7B commits use their actual timestamps. Code, prompt pairs, small projected arrays and scalar results are included. Model weights, raw hidden activations and private caches are excluded.

---

## Earlier study on four smaller models

[Read the original eight-page report](activation-geometry.pdf) · [Mathematical appendix](docs/theory.md) · [Prior work](docs/prior-art.md) · [Reproduce](docs/reproduce.md)

### Main replication

On 512 new articles, the paired donor-aware fit reduced the KL error in predicting the joint edit’s next-token distribution relative to PCA by **24.4%** (95% interval 14.9% to 34.7%), pooling the KL ratios across models and depths on the log scale. It won in 15 of 16 model-by-depth settings, and in 57.0% of individual site-passage comparisons. It optimizes a second-order estimate of the error from adding the four effects, weighted by actual differences between natural passages. The scale-invariant method is a separate diagnostic.

![Ratios by block and method with paired intervals](replication.png)

| Base checkpoint or subset | Paired vs PCA, 95% interval | Sites won | Normal vs PCA, 95% interval |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 0.747 [0.588, 0.890] | 4 of 4 | 0.745 [0.617, 0.871] |
| Qwen2.5-1.5B | 0.779 [0.693, 0.883] | 4 of 4 | 1.030 [0.944, 1.106] |
| Qwen2.5-3B | 0.824 [0.566, 1.150] | 4 of 4 | 0.787 [0.553, 1.142] |
| SmolLM2-1.7B | 0.682 [0.556, 0.811] | 3 of 4 | 0.509 [0.426, 0.616] |
| First two models | 0.763 [0.665, 0.863] | 8 of 8 | 0.876 [0.790, 0.951] |
| Two later models | 0.749 [0.586, 0.925] | 7 of 8 | 0.633 [0.515, 0.772] |
| All four models | 0.756 [0.653, 0.851] | 15 of 16 | 0.745 [0.654, 0.836] |

Each entry is the geometric mean across sites of ratios of mean full-vocabulary KL, with a paired 95% percentile interval. Below 1 favors the listed method. We resampled 256 two-article donor pairs 5,000 times, sharing each draw across all models, methods and depths. These intervals condition on the chosen checkpoints and fixed fitted axes. The four depths per model are correlated. Only the paired versus PCA replication was designated the main follow-up contrast.

- **Back to absolute units.** Across all replication site-passage combinations, the average KL from the true joint output was 0.054728 nats for no edit, 0.004986 for PCA and 0.004218 for the paired fit. The median 4D projection retained 8.1% of the full donor difference’s squared length.
- **Stronger controls.** Paired versus raw curvature gave 0.984 [0.918, 1.071]. Paired versus motion alone gave 0.899 [0.868, 0.936]. A factorized fit using all combinations of training Hessians and donor displacements gave 0.722 [0.614, 0.825] against PCA. Directly comparing paired with factorized gives 1.048 [1.008, 1.088]. These comparisons are descriptive.
- **Sensitivity.** Leaving one article pair out changed the pooled ratio to between 0.724 and 0.778. Trimming the largest 1% of maximum errors within each site gave 0.818. [Details](results/sensitivity.csv)

### A high-variance result

The 3B model alone has a paired ratio of 0.824 [0.566, 1.150]. The interval includes 1. At block 9, two article pairs accounted for 66.2% of summed PCA loss. Replaying the union of the two highest-error passages for each of PCA and paired through complete Transformers sequences recovered all eight measured KL values within 0.013% relative error. See [the replay](results/outlier-replay.csv) and [concentration by site](results/concentration.csv). We kept all observations.

### What changed during the study

1. The [original plan](docs/experiment-plan.md) fit axes on 96 passages from 48 WikiText-2 validation articles. We tested on 48 separate articles and 48 excerpts from eight books at 32 tokens per passage. The normal-curvature fit beat PCA on KL at 10 of 16 sites overall. On Qwen 1.5B it lost at all three earlier sites.
2. After inspecting the two smaller Qwen models, we [specified two displacement-aware fits](docs/follow-up.md). Qwen 3B and SmolLM2 1.7B were evaluated after this decision, using the same texts. A local improvement can disappear downstream. At Qwen 3B block 9 on the original sample the paired fit lowered local squared error 14% but raised KL 11%.
3. Before any inference on the [512 new articles](docs/replication-plan.md), we fixed the 64-token replication protocol, contrast and pooling rule. The ratio for the two later models was 0.749 [0.586, 0.925]. The replication changes both context length and donor sampling. The project has no external preregistration.

### What the mathematics buys us

Pairwise tests can miss an inconsistency. In three or more dimensions two pairs sharing one direction can need different derivatives of the same gain. [Sections 1–4](docs/theory.md) give an exact shared least-squares test, a 3D counterexample, a neighborhood result derived from the classical Darboux equations, a quantitative stability bound, and a small-step limit. Under the sampled PCA frames, the normal Gram is numerically full rank on all held-out sites in 2D, 4D and 8D. The smallest observed ratio of extremal eigenvalues was 0.0161. This obstructs exact second-order separation even allowing invertible slanted axes **within those subspaces**.

There are two ways to check the optimizer. The spectral certificate uses fourth-order frame symmetry. A quadratic certificate uses idempotence on the traceless subspace. Across 48 normal, paired and factorized 4D training fits, the largest verified relative gap was 3.65e-11. In 8D the largest training gap for the normal fit was 0.00254. We computed the bounds in floating point without interval arithmetic. They do not certify optimality for future text or next-token KL.

We also fit the strict shared-scale criterion directly in a post hoc derivative-only check. Its pooled held-out local loss relative to the normal fit ranged from 0.99752 to 1.00121 across sites. The maximum remaining training gap for this harder fit was 3.62%. The distinction is mathematically real and small on the sampled data. The paired donor-aware fit uses the raw Hessian. Its gains cannot be attributed to scale correction.

### Verify and reuse

Use Python 3.11 from the repository root. The following checks use only the published numerical data. The [reproduction guide](docs/reproduce.md) also covers loading and verifying the original weights and recomputing every intervention.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python verify_weighted.py
python verify.py
python verify_shared.py
python test_geometry.py
python audit.py
```

[Per-site losses](results/cells.csv) · [Paired comparisons](results/contrasts.csv) · [Derivative tests](results/geometry-summary.csv) · [Finite scale checks](results/corner-summary.csv) · [Propagation](results/transmission.csv) · [Pinned inputs](results/weights.json)

The [earlier pilot](pilot/research_note.md) and [five-model planar study](planar/REPORT.md) are archived with their own protocols. They do not contribute to the pooled result above. The [novelty review](docs/prior-art.md) explains the substantial overlap with prior work. No unique dictionary of human concepts or increase in task accuracy is established.

The first 21 commits were assembled on December 19, 2026 in Toronto. Some of their Git author dates and times were assigned for contribution-calendar display. Committer timestamps record actual commit times. Model weights, original passages, raw hidden vectors and private caches are excluded.
