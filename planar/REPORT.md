# Which directions in an LLM behave like separate features?

**Exploratory research report · 19 December 2026**  
Five base language models, three independently trained sparse autoencoders and two tests of predictive usefulness

## Finding

A model can have a reproducible pair of directions that **minimizes** interaction even when no pair can **eliminate** it. Confusing these claims makes it easy to overinterpret a feature discovery.

I derived a test that distinguishes these possibilities locally in a two-dimensional activation plane. It allows both nonorthogonal directions and an arbitrary positive, input-dependent rescaling of the output. Applied to the ten main model-by-split settings, it found a substantial obstruction to exact additivity in all ten. Approximate axes nevertheless transferred to new inputs, with mixed evidence for practical gains over simpler baselines.

This is a partial answer to a mathematical question about downstream computation. It does not recover a unique dictionary of the concepts an LLM stores.

![Comparison with PCA on two evaluation sets](comparison.png)

## What was known before this experiment?

The original proposal overstated novelty. The search covered arXiv and full-text literature search, OpenReview, proceedings, research blogs and checkpoint documentation. I searched for feature identifiability, joint diagonalization, additive index models, mixed Hessians, sparse autoencoder rotations, intervention interactions, final normalization, projective geometry and gated ridge functions. A negative search cannot establish priority or cover unpublished lab work.

| Closest work | What it already does | What remains to test here |
|---|---|---|
| [The Hessian Penalty](https://arxiv.org/abs/2008.10599) and [sparse additive decompositions](https://arxiv.org/abs/2403.15563) | Find coordinates with small mixed derivatives or sparse interactions. | Separate genuine interactions in the readout from arbitrary output rescaling. |
| [Behavioral Compositionality of Sparse Autoencoder Representations](https://arxiv.org/abs/2610.21261) | Measures additivity of feature coalitions and compares learned coordinates with sum-preserving rotations. This is the closest empirical overlap. | Test all candidate axes in a chosen plane locally and transfer the fit to new contexts and actual model interventions. Our signed edits differ from their coalition interventions. |
| [Unstable Features, Reproducible Subspaces](https://arxiv.org/abs/2606.12138) and [multidimensional features](https://arxiv.org/abs/2405.14860) | Study seed dependence, common subspaces and irreducibility using different criteria. | Distinguish changes within a matched plane from discrepancies between planes. Pairwise matching does not cover general higher-dimensional ambiguity. |
| [Local Interaction Basis](https://arxiv.org/abs/2405.10928) and [Jacobian SAEs](https://arxiv.org/abs/2502.18147) | Use derivatives to find computationally relevant directions. | Compare with a first-derivative baseline. The baseline here operates on a restricted plane and does not reproduce either complete method. |
| [Explorations of Self-Repair](https://proceedings.mlr.press/v235/rushing24a.html) and [The Curse of Multiple Mediators](https://arxiv.org/abs/2606.27510) | Explain why normalization and joint interventions can change attribution. | Calculate the smallest mixed derivative left under **any** smooth positive rescaling at one point. |
| [Classical ridge functions](https://www.cambridge.org/core/books/abs/ridge-functions/uniqueness/95546F16FD60F54779B2D160577B5AEB), [additive decoders](https://arxiv.org/abs/2307.02598), [projective translation nets](https://arxiv.org/abs/1802.05063) and [Laplace invariants](https://eprints.gla.ac.uk/112436/1/112436.pdf) | Supply the mathematical background on uniqueness, separability, and compatibility across a surface. | Specialize the geometry to logits and turn it into a checkable language-model experiment. |
| [Identifiability of LLaMA-style decoders](https://arxiv.org/abs/2612.02679) | Studies parameter recovery from functions on soft tokens, modulo parameter symmetries. | Our question concerns the additive effects of directions inside an already known network. |

**Potential contribution.** I did not locate the exact combination of a scale-invariant local classification for LLM output effects, its finite intervention check, and the cross-seed comparison below. This is a candidate contribution. Crediting the underlying mathematics and demonstrating a practical advantage over ordinary Hessian fitting would be essential before claiming a new method.

## The test in plain language

1. Choose two directions in one layer. Apply small positive and negative edits along them. Read the entire vector of next-token scores.
2. Ask whether the joint response contains something that could not have come from the base output, either first-order response, or a change in the common multiplier on all scores. A scalar response throws away the information needed to tell these apart.
3. Accumulate the remaining mixed derivatives into a 3×3 matrix. Its kernel characterizes all independent pairs that can pass the second-order test, including slanted axes. An eigenvector gives the best orthogonal fit.
4. Freeze the choice of axes. In new prompts, measure four actual edited outputs. For each corner, measure its distance from the linear span of the other three after normalizing the outputs. A nonzero distance means rescaling alone cannot make that rectangle additive.

The [technical appendix](theory.md) gives the rank classification, the stronger condition required over an entire neighborhood, counterexamples, architecture-specific arguments for GELU and SwiGLU, and the derivation of a probability-weighted alternative. The rank test is exact in its mathematical setting. The application uses floating-point measurements.

## Experiments

I used public [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m), [160M](https://huggingface.co/EleutherAI/pythia-160m), [410M](https://huggingface.co/EleutherAI/pythia-410m), [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B). They were frozen throughout. The main intervention was at the normalized input of the last feedforward network, on the last token. Pythia uses LayerNorm and GELU. Qwen uses RMSNorm and SwiGLU.

### 1. Did the original pilot replicate?

I repeated the same 12 word pairs and compared the leading principal component plane with 100 random planes. Fit and test contained the same pairs with different prefixes. The entries count random planes with a four-corner scalar interaction at least as large as the PCA plane. Each condition fitted its own orientation. These ranks are descriptive.

| Model | Intact | Final scale held fixed |
|---|---:|---:|
| Pythia-14M | 3 | 100 |
| Pythia-160M | 55 | 98 |
| Pythia-410M | 19 | 12 |
| Qwen2.5-0.5B | 87 | 95 |
| Qwen2.5-1.5B | 1 | 1 |

**The dramatic ranking reversal did not generalize.** The 14M result reproduced with Transformers. The other models showed different patterns. Disjoint-pair results are included in [pilot.csv](results/pilot.csv).

### 2. What transfers across words?

I used 96 additional word associations and four prefixes. In one split the fit used 48 even-indexed first words under two prefixes. The test used the other 48 under the other two prefixes. I then reversed the word halves, keeping prefixes separated. Each model contributed 192 held-out prompts. Every plane came from PCA on the fitting data alone. The base step was a quarter of the root mean square of the fitted principal standard deviations.

| Model | Correct among 96 choices | Local RMS vs random rotation | Lower bound for any axes vs random | Finite RMS vs PCA | Finite RMS vs first derivatives |
|---|---:|---:|---:|---:|---:|
| Pythia-14M | 133/192 | 0.918 | 0.883 | 0.948 | 0.998 |
| Pythia-160M | 158/192 | 0.884 | 0.836 | 0.915 | 0.964 |
| Pythia-410M | 164/192 | 0.761 | 0.713 | 0.869 | 0.929 |
| Qwen2.5-0.5B | 161/192 | 0.810 | 0.798 | 0.958 | 0.998 |
| Qwen2.5-1.5B | 166/192 | 0.746 | 0.708 | 0.836 | 0.910 |

Lower ratios mean less interaction. The random reference is the exact square root of average squared interaction over uniform rotations **within the same plane**. The lower bound even allows a different best pair of unit-length axes for each test split, subject to sharing axes across the prompts in that split. On Qwen2.5-1.5B, the fitted pair retained 74.6% of the random reference. Even nonorthogonal axes must retain at least 70.8%. This makes complete separation implausible for the specified readout, while leaving room for a useful preferred orientation.

The smallest-to-largest eigenvalue ratio of the three-component Gram matrix was 0.176–0.408. The signal was well clear of numerical rank deficiency. For the four larger models, the average angle between fitted axes and the best rotation selected on the test set ranged from 0.47° to 2.96°. The in-plane optimum can therefore transfer even though an exactly additive solution is unavailable.

**Pressure tests.** In the four larger models, an exploratory subsample gave local fitted/random ratios of 0.743–0.888 for the PCA planes versus 0.950–0.989 averaged over random planes. The random controls matched first-order power via a scalar step adjustment, which cancels from the local ratio. Removing template means and equalizing first-derivative power within the plane preserved the qualitative effect. Reusing the associations’ planes and fitted axes on month and digit sequences gave average ratios below one in each model. Directly fitting the sequence tasks gave variable gains. These short, templated sequences cannot establish transfer to natural language generally.

**Important baseline.** Fitting ordinary mixed derivatives with the final scale fixed was almost tied with the invariant method on three of the four larger models. On the finite geometry metric, the fitted-to-fixed ratios were 0.961, 1.000, 1.001 and 1.000 in table order excluding 14M. Invariance is a guarantee about interpretation. The data give little reason to expect a universal gain from that correction alone.

### 3. Do separate interventions predict the joint intervention?

To keep the joint endpoint identical for every basis, I projected the difference between two prompts’ activations into the chosen plane. I ran each axis-aligned part independently and added their residual changes. I then applied the model’s true final normalization and output head to the predicted residual. I scored it against the actual joint edit. This tests the quality of an internal approximation. It does not improve the language model's answers.

**First test, 96 possible completions.** Across four donor permutations there were 768 paired interventions per model. The ratios of fitted to PCA mean KL error were 1.15, 1.96, 0.71, 1.00 and 0.69 in model order. Pythia-160M is a clear counterexample to the claim that lower local interaction guarantees better finite probability predictions.

**Fresh test, full vocabulary.** I froze a second design before evaluating 64 new adjectives under two new prefixes. All axes were refit using the 96 word pairs under the original two fitting prefixes. Each new prompt received one donor with the same prefix. The main table uses the full projected displacement. Each entry is mean KL from the true joint next-token distribution to the predicted distribution, in **millionths of a nat**. Smaller values are better.

| Model | PCA | First derivatives | Projected curvature | Fisher only | Fisher + donor sizes | Projected / PCA, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Pythia-14M | 36.64 | 42.57 | 45.59 | 41.88 | 40.60 | 1.24 [0.77, 1.84] |
| Pythia-160M | 6.64 | 7.30 | 5.97 | 6.64 | 6.93 | 0.90 [0.86, 0.96] |
| Pythia-410M | 9.73 | 7.69 | 6.61 | 6.69 | 6.70 | 0.68 [0.54, 0.88] |
| Qwen2.5-0.5B | 92.68 | 59.15 | 64.50 | 63.32 | 85.32 | 0.70 [0.39, 1.20] |
| Qwen2.5-1.5B | 35.70 | 23.49 | 12.31 | 12.19 | 13.19 | 0.34 [0.18, 0.86] |

The 65.5% relative reduction on Qwen2.5-1.5B was only **0.0000234 nats**. The edit changed the original top token in 5/128 cases. Both fitted and PCA predictions matched the actual post-edit top token in 128/128. The Fisher-only baseline slightly beat the projected approach on that model. The rule using both donor sizes and Fisher weighting did not consistently win.

Intervals are 5,000 paired percentile bootstrap resamples over input words, grouping their prefixes. They condition on training examples, model weights, template choices and sampled donor assignments. Shared donors introduce dependence, and the intervals do not capture that uncertainty or adjust for multiple comparisons. One example accounted for 37% of the fitted error on Pythia-160M. The follow-up is exploratory. All raw measurements, including one-tenth doses and logits added without recomputing normalization, are in the archive.

### 4. Did the feature extractors disagree in the way we expected?

I examined [three public 32,768-feature TopK autoencoders](https://huggingface.co/dwightware4/sae-pythia-160m-32k-3seeds) trained with independent initializations on Pythia-160M block 5 MLP outputs, with zero-based numbering. The discovery set consisted of 48 even-indexed anchors and the first two templates. On these inputs the reconstruction fraction of variance unexplained was 0.432–0.440, an important limitation.

I selected 225 seed-0 features active on 3–40 distinct anchors. Requiring at least one joint activation and absolute within-pair cosine at most 0.5 gave 8,639 candidate pairs. A match in another seed needed both principal cosines at least 0.85 and within-pair absolute cosine at most 0.5. I checked every qualifying partner pair by screening on the necessary projection length and then verifying both principal cosines.

**754 seed-0 pairs matched both other runs.** After separating the tilt of one plane relative to another from the nearest orthogonal change of axes inside it, the largest folded rotation across all qualifying matches of these pairs was 7.85°. The median was about 0.2° for each comparison. A preliminary raw cosine screen had flagged 22 apparent disagreements among the best matches. It had conflated tilt and rotation.

For 12 disjoint pairs selected across three overlap categories, I propagated edits through the remaining six blocks. Re-fitting axes reduced finite interaction relative to the symmetrically orthogonalized seed-0 pair in just **4/12** cases. The largest reduction was about 26%. This gives little support for routinely replacing the learned SAE axes. This screen favors shared pairs, excludes many rare features, reuses features across candidate pairs and covers one layer. Ambiguity in larger groups of features remains open.

## What I would claim in a paper

**Defensible now.** There is a sharp local classification for two edited directions under unknown positive output scaling. In the tested planes, the best axes can be stable even though every pair leaves a measurable interaction. The empirical usefulness of those axes depends on the response metric.

**Unsupported now.** A universal dictionary, a semantic interpretation of the fitted directions, a general law of model scale, or a reliable win over all derivative baselines. Two separately stored variables can still be multiplied downstream. The evidence concerns their use at specific sites.

**ICML assessment.** A credible research lead with working code and falsifiable predictions. I would not submit these experiments alone as a definitive solution or predict an award. The most informative next test is to predict, before intervention, which independently learned feature groups will transfer across nonadjacent layers and natural corpora. It should include larger subspaces, shape-matched random controls, independent model runs and a held-out practical task where the intervention changes decisions. That would address the gap between the present geometric result and a broadly useful discovery.

[Derivations](theory.md) · [Run instructions](README.md) · [Local study plan](design.md) · [Follow-up plan](newplan.md) · [Summary data](results/overview.csv) · [Prediction data](results/prediction.csv)
